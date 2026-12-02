import random

import pytest
from helpers import amb, center, hosp, m2, units

from src.rescue_ai.coordinator.operations import (
    IncidentClosed, IncidentExists, PreemptionPolicy, UnknownIncident,
)
from src.rescue_ai.coordinator.replanning import (
    AmbulanceAvailable, AmbulanceUnavailable, CasualtiesIncreased, FireDetected,
    HospitalCapacityChanged, HospitalFull, RoadBlocked, RoadCleared, parse_event,
)

# Three ALS units and no BLS: BLS slots must be covered by ALS, so every incident
# competes for the same three units.
ALS_ONLY = [amb(1, "C", ["ALS"]), amb(2, "B", ["ALS"]), amb(3, "D", ["ALS"])]
HOSPITALS = [hosp(1, "E", ["TRAUMA"], 10), hosp(2, "A", [], 10), hosp(3, "B", ["TRAUMA"], 10)]


def ops(ambulances=None, hospitals=None, **kw):
    return center(ambulances or ALS_ONLY, hospitals or HOSPITALS, **kw)


def holders(c):
    return c.ledger.snapshot()["ambulances"]


# ------------------------------------------------------------ exclusivity
def test_second_incident_cannot_use_units_held_by_first():
    c = ops([amb(1, "C", ["ALS"]), amb(2, "B", ["BLS"]), amb(3, "D", ["BLS"]), amb(4, "F", ["BLS"])])
    a = c.open_incident(m2(1, 0), "E", incident_id="A").updates["A"].decision
    b = c.open_incident(m2(0, 2), "E", incident_id="B").updates["B"].decision
    assert not set(units(a)) & set(units(b))
    assert all(owner in ("A", "B") for owner in holders(c).values())


def test_beds_are_not_double_booked():
    c = ops(hospitals=[hosp(1, "E", ["TRAUMA"], 3), hosp(2, "A", [], 10)])
    c.open_incident(m2(1, 2), "E", incident_id="A")
    c.open_incident(m2(1, 2), "E", incident_id="B")
    beds = c.ledger.snapshot()["beds"]
    assert sum(beds["HOSP-1"].values()) <= 3
    placed = sum(e["patients"] for i in ("A", "B")
                 for e in c.get(i).decision.hospital_allocation)
    assert placed == 6                                  # everyone still has a bed


def test_incident_keeps_its_own_units_when_replanned():
    c = ops([amb(1, "C", ["ALS"]), amb(2, "B", ["BLS"]), amb(3, "D", ["BLS"])])
    c.open_incident(m2(1, 0), "E", incident_id="A")
    before = units(c.get("A").decision)
    c.handle_event(RoadBlocked("C", "E"), "A")
    assert set(before) <= set(units(c.get("A").decision))


# ------------------------------------------------------------- reallocation
def test_higher_priority_incident_takes_unit_from_lower():
    c = ops()
    minor = c.open_incident(m2(0, 3), "C", incident_id="MINOR").updates["MINOR"].decision
    assert minor.priority == "MEDIUM" and len(units(minor)) == 2
    result = c.open_incident(m2(2, 0), "E", incident_id="MAJOR")        # HIGH, needs 2 ALS
    major = result.updates["MAJOR"].decision
    assert major.priority == "HIGH"
    assert major.unfilled_als == 0 and len(units(major)) == 2           # shortfall solved
    assert len(result.reallocations) == 1
    r = result.reallocations[0]
    assert r["from_incident"] == "MINOR" and r["to_incident"] == "MAJOR"
    donor = c.get("MINOR").decision
    assert r["ambulance_id"] not in units(donor)
    assert len(units(donor)) == 1                       # donor keeps its minimum unit
    assert donor.unfilled_bls == 1                      # and its shortfall is reported
    assert not set(units(donor)) & set(units(major))
    assert donor.needs_human_review and major.needs_human_review
    assert any("reallocated" in r.lower() for r in donor.review_reasons)
    assert any("Reallocated" in r for r in major.review_reasons)
    assert "MINOR" in result.updates                    # donor replanned in same operation


def test_equal_priority_never_preempts():
    c = ops()
    c.open_incident(m2(0, 3), "C", incident_id="ONE")
    result = c.open_incident(m2(0, 3), "E", incident_id="TWO")
    assert result.reallocations == []
    two = c.get("TWO").decision
    assert two.unfilled_bls == 1 and two.needs_human_review
    assert len(units(c.get("ONE").decision)) == 2       # first come, first served


def test_high_priority_incidents_are_protected_by_default():
    c = ops()
    c.open_incident(m2(1, 2), "C", incident_id="HIGH1")                 # HIGH, holds 2
    assert c.get("HIGH1").decision.priority == "HIGH"
    result = c.open_incident(m2(3, 0), "E", incident_id="CRIT")         # CRITICAL, needs 3
    crit = c.get("CRIT").decision
    assert result.reallocations == []
    assert crit.unfilled_als == 2 and crit.needs_human_review
    assert len(units(c.get("HIGH1").decision)) == 2


def test_policy_can_allow_raiding_high_priority():
    c = ops(policy=PreemptionPolicy(protect_priority="CRITICAL"))
    c.open_incident(m2(1, 2), "C", incident_id="HIGH1")
    c.open_incident(m2(3, 0), "E", incident_id="CRIT")
    assert len(units(c.get("HIGH1").decision)) == 1
    assert c.get("CRIT").decision.unfilled_als == 1                      # improved from 2


def test_donor_keeps_minimum_unit_by_default():
    c = ops([amb(1, "C", ["ALS"]), amb(2, "B", ["ALS"])])
    c.open_incident(m2(0, 1), "C", incident_id="LOW1")                  # holds 1
    result = c.open_incident(m2(2, 0), "E", incident_id="MAJOR")
    assert result.reallocations == []
    assert len(units(c.get("LOW1").decision)) == 1
    assert c.get("MAJOR").decision.unfilled_als == 1


def test_preemption_can_be_disabled():
    c = ops(policy=PreemptionPolicy(enabled=False))
    c.open_incident(m2(0, 3), "C", incident_id="MINOR")
    result = c.open_incident(m2(2, 0), "E", incident_id="MAJOR")
    assert result.reallocations == []
    assert c.get("MAJOR").decision.unfilled_als == 1


def test_bls_unit_cannot_cover_als_shortfall():
    c = ops([amb(1, "C", ["BLS"]), amb(2, "B", ["BLS"]), amb(3, "D", ["ALS"])])
    c.open_incident(m2(0, 3), "C", incident_id="MINOR")                 # takes BLS units
    result = c.open_incident(m2(2, 0), "E", incident_id="MAJOR")
    assert c.get("MAJOR").decision.unfilled_als >= 1                    # BLS can't fill ALS
    assert all(r["type"] == "ALS" for r in result.reallocations)


# ------------------------------------------------------------------ closing
def test_closing_releases_resources_and_replans_waiting_incident():
    c = ops()
    c.open_incident(m2(0, 3), "C", incident_id="ONE")
    c.open_incident(m2(0, 3), "E", incident_id="TWO")
    assert c.get("TWO").decision.unfilled_bls == 1
    result = c.close_incident("ONE")
    assert c.get("ONE").closed
    assert holders(c).get("AMB-1") != "ONE"
    assert "ONE" not in set(holders(c).values())
    assert c.get("TWO").decision.unfilled_bls == 0
    assert result.updates["TWO"].components_rerun == [
        "ambulance_search", "hospital_search", "coordinator"]


def test_closed_incident_rejects_events_and_id_reuse():
    c = ops()
    c.open_incident(m2(0, 1), "E", incident_id="X")
    c.close_incident("X")
    with pytest.raises(IncidentClosed):
        c.handle_event(FireDetected(), "X")
    with pytest.raises(IncidentClosed):
        c.close_incident("X")
    with pytest.raises(IncidentExists):
        c.open_incident(m2(0, 1), "E", incident_id="X")


# ------------------------------------------------------------- event scoping
def test_unit_failure_replans_only_its_holder():
    c = ops([amb(i, n, ["ALS"]) for i, n in enumerate("CBDAF", 1)])
    c.open_incident(m2(1, 0), "E", incident_id="A")
    c.open_incident(m2(1, 0), "A", incident_id="B")
    victim = units(c.get("A").decision)[0]
    result = c.handle_event(AmbulanceUnavailable(victim))
    assert set(result.updates) == {"A"} and result.unaffected == ["B"]
    assert victim not in units(c.get("A").decision)
    assert c.get("A").decision.unfilled_als == 0


def test_unit_failure_of_free_ambulance_changes_no_plan():
    c = ops([amb(i, n, ["ALS"]) for i, n in enumerate("CBDAF", 1)])
    c.open_incident(m2(1, 0), "E", incident_id="A")
    free = next(a for a in ("AMB-1", "AMB-2", "AMB-3", "AMB-4", "AMB-5")
                if a not in holders(c))
    result = c.handle_event(AmbulanceUnavailable(free))
    assert result.updates == {}


def test_road_event_replans_every_open_incident():
    c = ops()
    c.open_incident(m2(0, 1), "E", incident_id="A")
    c.open_incident(m2(0, 1), "C", incident_id="B")
    result = c.handle_event(RoadBlocked("B", "C"))
    assert set(result.updates) == {"A", "B"}
    assert c.resource_agent.route_agent.blocked_roads == [("B", "C")]
    c.handle_event(RoadCleared("B", "C"))
    assert c.resource_agent.route_agent.blocked_roads == []


def test_hospital_full_replans_only_incidents_using_it():
    c = ops(hospitals=[hosp(1, "E", ["TRAUMA"], 3), hosp(2, "A", [], 20),
                       hosp(3, "D", ["TRAUMA"], 20)])
    c.open_incident(m2(0, 1), "A", incident_id="A")
    c.open_incident(m2(1, 1), "D", incident_id="B")
    used = {e["hospital_id"] for e in c.get("A").decision.hospital_allocation}
    other_used = {e["hospital_id"] for e in c.get("B").decision.hospital_allocation}
    target = next(iter(used - other_used)) if used - other_used else None
    if target is None:
        pytest.skip("both incidents chose the same hospital in this layout")
    result = c.handle_event(HospitalFull(target))
    assert set(result.updates) == {"A"}
    assert target not in {e["hospital_id"] for e in c.get("A").decision.hospital_allocation}


def test_returning_unit_helps_incident_with_shortfall():
    c = ops([amb(1, "C", ["ALS"]), amb(2, "B", ["ALS", ], status="unavailable")])
    c.open_incident(m2(2, 0), "E", incident_id="A")
    assert c.get("A").decision.unfilled_als == 1
    result = c.handle_event(AmbulanceAvailable("AMB-2"))
    assert "A" in result.updates
    assert c.get("A").decision.unfilled_als == 0


def test_world_event_addressed_to_incident_always_returns_its_plan():
    c = ops()
    c.open_incident(m2(0, 1), "E", incident_id="A")
    result = c.handle_event(HospitalCapacityChanged("HOSP-2", 5), "A")
    assert "A" in result.updates


def test_casualties_event_replans_only_that_incident_and_can_trigger_reallocation():
    c = ops()
    c.open_incident(m2(0, 3), "C", incident_id="MINOR")
    c.open_incident(m2(1, 0), "E", incident_id="B")
    result = c.handle_event(CasualtiesIncreased(additional_severe=1), "B")
    assert c.get("B").decision.priority in ("HIGH", "CRITICAL")
    assert c.get("B").decision.unfilled_als == 0
    assert result.updates["B"].event["type"] == "casualties_increased"


# ----------------------------------------------------------------- bad input
def test_errors_are_typed_and_change_nothing():
    c = ops()
    c.open_incident(m2(0, 1), "E", incident_id="A")
    before = (c.snapshot(), len(c.get("A").history))
    with pytest.raises(UnknownIncident):
        c.get("NOPE")
    with pytest.raises(UnknownIncident):
        c.handle_event(FireDetected(), "NOPE")
    with pytest.raises(ValueError):
        c.handle_event(FireDetected())                       # needs an incident
    with pytest.raises(ValueError):
        c.handle_event(AmbulanceUnavailable("AMB-999"))
    with pytest.raises(ValueError):
        c.handle_event(RoadBlocked("A", "E"))                # no such road
    with pytest.raises(ValueError):
        c.open_incident(m2(0, 1), "Z", incident_id="BAD")    # unknown node
    assert "BAD" not in c.controllers
    assert (c.snapshot(), len(c.get("A").history)) == before


def test_internal_events_cannot_be_sent_from_outside():
    c = ops()
    c.open_incident(m2(0, 1), "E", incident_id="A")
    with pytest.raises(ValueError):
        parse_event({"type": "resources_freed"})
    from src.rescue_ai.coordinator.replanning import ResourcesFreed
    with pytest.raises(ValueError):
        c.handle_event(ResourcesFreed(), "A")


# --------------------------------------------------------------- stress test
def check_invariants(c):
    agent = c.resource_agent
    status = {a["ambulance_id"]: a["status"] for a in agent.ambulances}
    beds = {h["hospital_id"]: h["available_beds"] for h in agent.hospitals}
    seen: dict[str, str] = {}
    used_beds: dict[str, int] = {}
    for ctrl in c.open_controllers():
        d = ctrl.decision
        for u in units(d):
            assert u not in seen, f"{u} promised to both {seen[u]} and {ctrl.incident_id}"
            seen[u] = ctrl.incident_id
            assert status[u] == "available", f"{u} is unavailable but dispatched"
            assert c.ledger.owner_of(u) == ctrl.incident_id
        for e in d.hospital_allocation:
            used_beds[e["hospital_id"]] = used_beds.get(e["hospital_id"], 0) + e["patients"]
        placed = sum(e["patients"] for e in d.hospital_allocation)
        need = max(1, ctrl.state.injured)
        assert placed + d.unplaced_patients == need
    for hid, n in used_beds.items():
        assert n <= beds[hid], f"{hid} over-booked: {n} patients for {beds[hid]} beds"
    for u, owner in c.ledger.snapshot()["ambulances"].items():
        assert owner in {x.incident_id for x in c.open_controllers()}


@pytest.mark.parametrize("seed", range(8))
def test_random_operations_keep_invariants(seed):
    rng = random.Random(seed)
    nodes = "ABCDEF"
    fleet = [amb(i, rng.choice(nodes + "GH"), [rng.choice(["ALS", "BLS"])]) for i in range(1, 11)]
    hospitals = [hosp(i, rng.choice(nodes), ["TRAUMA"] if rng.random() < .5 else [],
                      rng.randint(2, 9)) for i in range(1, 5)]
    c = ops(fleet, hospitals)
    n_open = 0
    for step in range(40):
        action = rng.random()
        open_ids = [x.incident_id for x in c.open_controllers()]
        try:
            if action < 0.25 or not open_ids:
                n_open += 1
                c.open_incident(m2(rng.choice([0, 0, 1, 2, 3]), rng.randint(0, 5)),
                                rng.choice(nodes), incident_id=f"I{n_open}",
                                fire_reported=rng.random() < .2,
                                traffic_level=round(rng.random(), 2))
            elif action < 0.4:
                c.handle_event(CasualtiesIncreased(rng.randint(0, 2), rng.randint(0, 2) or 1),
                               rng.choice(open_ids))
            elif action < 0.5:
                c.handle_event(FireDetected(), rng.choice(open_ids))
            elif action < 0.6:
                c.handle_event(AmbulanceUnavailable(rng.choice(fleet)["ambulance_id"]))
            elif action < 0.68:
                c.handle_event(AmbulanceAvailable(rng.choice(fleet)["ambulance_id"]))
            elif action < 0.78:
                road = rng.choice([("A", "B"), ("B", "C"), ("B", "D"), ("C", "E"), ("D", "E"), ("F", "D")])
                c.handle_event(RoadBlocked(*road))
            elif action < 0.84:
                blocked = c.resource_agent.route_agent.blocked_roads
                if blocked:
                    c.handle_event(RoadCleared(*rng.choice(blocked)))
            elif action < 0.92:
                c.handle_event(HospitalCapacityChanged(
                    rng.choice(hospitals)["hospital_id"], rng.randint(0, 9)))
            else:
                c.close_incident(rng.choice(open_ids))
        except ValueError:
            pass            # e.g. blocking an already-blocked road; state must stay sane
        check_invariants(c)
