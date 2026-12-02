import pytest
from fastapi.testclient import TestClient

from src.rescue_ai import api
from src.rescue_ai.api import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def fresh_database(tmp_path):
    """Every test gets its own empty incident database and a pristine world."""
    api.configure_operations(tmp_path / "api.sqlite")
    yield


def test_decide_with_node_and_counts():
    r = client.post("/agents/coordinator/decide", json={
        "incident_location": "E", "severe_patients": 1, "non_severe_patients": 2,
        "traffic_level": 0.3,
    })
    assert r.status_code == 200
    body = r.json()
    assert body["model2"]["incident_severity"] == "HIGH"
    assert body["decision"]["dispatch_ambulances"]
    assert body["decision"]["hospital"]["hospital_id"].startswith("HOSP-")
    assert "disclaimer" in body["decision"]


def test_decide_with_gps_snaps_to_node():
    r = client.post("/agents/coordinator/decide", json={
        "latitude": 28.687149, "longitude": 77.214207, "non_severe_patients": 1,
    })
    assert r.status_code == 200
    assert r.json()["incident_node"] == "B"
    assert r.json()["snap_distance_m"] < 500


def test_decide_rejects_out_of_area_gps():
    r = client.post("/agents/coordinator/decide", json={
        "latitude": 19.07, "longitude": 72.87})
    assert r.status_code == 422


def test_decide_requires_a_location():
    assert client.post("/agents/coordinator/decide", json={}).status_code == 422


def test_decide_rejects_unknown_node_and_bad_values():
    assert client.post("/agents/coordinator/decide",
                       json={"incident_location": "Z"}).status_code == 422
    assert client.post("/agents/coordinator/decide", json={
        "incident_location": "E", "severe_patients": -1}).status_code == 422
    assert client.post("/agents/coordinator/decide", json={
        "incident_location": "E", "traffic_level": 3}).status_code == 422


def test_incident_lifecycle():
    r = client.post("/agents/coordinator/incidents", json={
        "incident_id": "T-LIFECYCLE", "incident_location": "E",
        "severe_patients": 1, "non_severe_patients": 1})
    assert r.status_code == 201
    plan = r.json()["plan"]
    assert plan["revision"] == 0

    assert client.post("/agents/coordinator/incidents", json={
        "incident_id": "T-LIFECYCLE", "incident_location": "E"}).status_code == 409

    hospital = plan["decision"]["hospital"]["hospital_id"]
    r = client.post("/agents/coordinator/incidents/T-LIFECYCLE/events",
                    json={"type": "hospital_full", "hospital_id": hospital})
    assert r.status_code == 200
    update = r.json()
    assert update["revision"] == 1
    assert update["components_rerun"] == ["hospital_search", "coordinator"]
    assert update["decision"]["hospital"]["hospital_id"] != hospital

    r = client.post("/agents/coordinator/incidents/T-LIFECYCLE/events",
                    json={"type": "road_blocked", "node_a": "C", "node_b": "E"})
    assert r.status_code == 200

    r = client.get("/agents/coordinator/incidents/T-LIFECYCLE")
    body = r.json()
    assert [h["revision"] for h in body["history"]] == [0, 1, 2]
    assert body["blocked_roads"] == [["C", "E"]]


def test_event_errors():
    assert client.post("/agents/coordinator/incidents/NOPE/events",
                       json={"type": "fire_detected"}).status_code == 404
    client.post("/agents/coordinator/incidents", json={
        "incident_id": "T-ERRORS", "incident_location": "E", "non_severe_patients": 1})
    assert client.post("/agents/coordinator/incidents/T-ERRORS/events",
                       json={"type": "meteor"}).status_code == 422
    assert client.post("/agents/coordinator/incidents/T-ERRORS/events",
                       json={"type": "ambulance_unavailable",
                             "ambulance_id": "AMB-999"}).status_code == 422
    assert client.get("/agents/coordinator/incidents/NOPE").status_code == 404


def test_existing_endpoints_unaffected():
    assert client.get("/health").status_code == 200


# ----------------------------------------------------- multiple incidents (API)
def open_incident(**body):
    return client.post("/agents/coordinator/incidents", json=body)


def test_two_incidents_do_not_share_ambulances():
    a = open_incident(incident_id="A", incident_location="E", severe_patients=1)
    b = open_incident(incident_id="B", incident_location="C", severe_patients=1)
    assert a.status_code == b.status_code == 201
    ua = {u["ambulance_id"] for u in a.json()["plan"]["decision"]["dispatch_ambulances"]}
    ub = {u["ambulance_id"] for u in b.json()["plan"]["decision"]["dispatch_ambulances"]}
    assert ua and ub and not ua & ub
    listing = client.get("/agents/coordinator/incidents").json()["incidents"]
    assert {i["incident_id"] for i in listing} == {"A", "B"}


def test_reallocation_is_reported_over_the_api():
    """Two MEDIUM incidents drain the BLS units, so the second one ends up holding
    ALS units; a CRITICAL incident then needs those ALS units."""
    assert open_incident(incident_id="M1", incident_location="E",
                         non_severe_patients=5).status_code == 201
    m2_plan = open_incident(incident_id="M2", incident_location="E",
                            non_severe_patients=5).json()["plan"]["decision"]
    held_by_m2 = {u["ambulance_id"] for u in m2_plan["dispatch_ambulances"]}
    assert all(u["type"] == "ALS" for u in m2_plan["dispatch_ambulances"])

    body = open_incident(incident_id="BIG", incident_location="E", severe_patients=4).json()
    big = body["plan"]["decision"]
    assert big["priority"] == "CRITICAL"

    moves = body["reallocations"]
    assert len(moves) == 2                                   # M2 keeps one unit
    for move in moves:
        assert move["from_incident"] == "M2" and move["to_incident"] == "BIG"
        assert move["type"] == "ALS" and move["ambulance_id"] in held_by_m2
    moved = {m["ambulance_id"] for m in moves}
    assert moved <= {u["ambulance_id"] for u in big["dispatch_ambulances"]}
    assert big["needs_human_review"] and any("Reallocated" in r for r in big["review_reasons"])

    donor = body["other_incidents"]["M2"]
    assert donor["notes"] and donor["decision"]["needs_human_review"]
    left = {u["ambulance_id"] for u in donor["decision"]["dispatch_ambulances"]}
    assert len(left) == 1 and not left & moved               # donor keeps its minimum
    assert donor["decision"]["unfilled_bls"] == 2            # and its shortfall is reported
    assert "M1" not in body["other_incidents"]               # BLS-only incident untouched

    ledger = client.get("/agents/coordinator/operations").json()["ledger"]["ambulances"]
    assert all(ledger[m] == "BIG" for m in moved)


def test_close_releases_resources():
    open_incident(incident_id="A", incident_location="E", severe_patients=1)
    held = client.get("/agents/coordinator/operations").json()["ledger"]["ambulances"]
    assert held
    r = client.post("/agents/coordinator/incidents/A/close")
    assert r.status_code == 200 and r.json()["scope"] == "close"
    assert client.get("/agents/coordinator/operations").json()["ledger"]["ambulances"] == {}
    assert client.get("/agents/coordinator/incidents/A").json()["status"] == "closed"


def test_closed_incident_conflicts():
    open_incident(incident_id="A", incident_location="E", non_severe_patients=1)
    client.post("/agents/coordinator/incidents/A/close")
    assert client.post("/agents/coordinator/incidents/A/events",
                       json={"type": "fire_detected"}).status_code == 409
    assert client.post("/agents/coordinator/incidents/A/close").status_code == 409
    assert open_incident(incident_id="A", incident_location="E").status_code == 409


def test_world_event_endpoint_only_replans_affected_incidents():
    open_incident(incident_id="A", incident_location="E", non_severe_patients=2)
    open_incident(incident_id="B", incident_location="C", non_severe_patients=2)
    r = client.post("/agents/coordinator/events",
                    json={"type": "road_blocked", "node_a": "B", "node_b": "C"})
    assert r.status_code == 200
    body = r.json()
    assert body["scope"] == "world" and set(body["updates"]) == {"A", "B"}
    ops = client.get("/agents/coordinator/operations").json()
    assert ops["blocked_roads"] == [["B", "C"]]


def test_world_event_for_free_unit_changes_nothing():
    open_incident(incident_id="A", incident_location="E", non_severe_patients=1)
    held = set(client.get("/agents/coordinator/operations").json()["ledger"]["ambulances"])
    free = next(a for a in ("AMB-101", "AMB-102", "AMB-104", "AMB-105", "AMB-106",
                            "AMB-107", "AMB-108") if a not in held)
    r = client.post("/agents/coordinator/events",
                    json={"type": "ambulance_unavailable", "ambulance_id": free})
    assert r.status_code == 200 and r.json()["updates"] == {}


def test_world_event_validation():
    assert client.post("/agents/coordinator/events",
                       json={"type": "fire_detected"}).status_code == 422   # needs an incident
    assert client.post("/agents/coordinator/events",
                       json={"type": "resources_freed"}).status_code == 422  # internal only
    assert client.post("/agents/coordinator/events",
                       json={"type": "ambulance_unavailable",
                             "ambulance_id": "AMB-999"}).status_code == 422


def test_incident_endpoint_returns_other_incident_changes():
    open_incident(incident_id="A", incident_location="E", non_severe_patients=2)
    open_incident(incident_id="B", incident_location="C", non_severe_patients=2)
    r = client.post("/agents/coordinator/incidents/A/events",
                    json={"type": "road_blocked", "node_a": "C", "node_b": "E"})
    body = r.json()
    assert body["incident_id"] == "A" and "B" in body["other_incidents"]


def test_radius_and_allocation_are_exposed_in_the_decision():
    r = client.post("/agents/coordinator/decide", json={
        "incident_location": "E", "severe_patients": 3})
    d = r.json()["decision"]
    assert d["search"]["ambulance_radius_km"] == 10.0
    assert d["search"]["ambulance_radius_expanded"] is True
    assert d["hospital_allocation"] and d["unplaced_patients"] == 0


# ------------------------------------------------------------- persistence (API)
def test_incidents_survive_a_restart(tmp_path):
    db = tmp_path / "persist.sqlite"
    api.configure_operations(db)
    open_incident(incident_id="KEEP", incident_location="E", severe_patients=1,
                  non_severe_patients=1)
    client.post("/agents/coordinator/events",
                json={"type": "road_blocked", "node_a": "C", "node_b": "E"})
    before = client.get("/agents/coordinator/incidents/KEEP").json()

    api.configure_operations(db)                 # simulate a server restart
    after = client.get("/agents/coordinator/incidents/KEEP").json()
    assert after["current_plan"] == before["current_plan"]
    assert after["blocked_roads"] == [["C", "E"]]
    assert [h["revision"] for h in after["history"]] == [0, 1]
    assert client.get("/agents/coordinator/operations").json()["store"]["warnings"] == []


def test_audit_trail_endpoint():
    open_incident(incident_id="AUD", incident_location="E", non_severe_patients=2)
    client.post("/agents/coordinator/incidents/AUD/events", json={"type": "fire_detected"})
    r = client.get("/agents/coordinator/incidents/AUD/audit")
    assert r.status_code == 200
    plans = r.json()["plans"]
    assert [p["revision"] for p in plans] == [0, 1]
    assert plans[1]["update"]["event"]["type"] == "fire_detected"
    assert client.get("/agents/coordinator/incidents/NOPE/audit").status_code == 404


def test_operations_overview_shape():
    open_incident(incident_id="OV", incident_location="E", non_severe_patients=2)
    body = client.get("/agents/coordinator/operations").json()
    assert {"incidents", "ledger", "blocked_roads", "store"} <= set(body)
    assert body["store"]["log_entries"] == 1
    assert body["incidents"][0]["incident_id"] == "OV"


def test_generated_incident_ids_are_unique():
    ids = {open_incident(incident_location="E", non_severe_patients=1).json()["incident_id"]
           for _ in range(4)}
    assert len(ids) == 4
