import copy

import pytest

from src.rescue_ai.coordinator import CoordinatorAgent
from src.rescue_ai.coordinator.adapter import (
    incident_node_from_report, model2_result_from_counts,
)
from src.rescue_ai.coordinator.evaluation import is_feasible
from src.rescue_ai.coordinator.replanning import (
    AmbulanceUnavailable, CasualtiesIncreased, FireDetected, HospitalCapacityChanged,
    HospitalFull, ReplanningController, RoadBlocked, RoadCleared,
    event_to_dict, parse_event,
)
from src.rescue_ai.resource_search_agent import (
    AMBULANCES, HOSPITALS, ResourceSearchAgent,
)
from src.rescue_ai.synthetic_map import create_synthetic_map, nearest_node


def amb(i, node, caps):
    return {"ambulance_id": f"AMB-{i}", "location": node, "status": "available",
            "capabilities": caps}


def hosp(i, node, caps, beds):
    return {"hospital_id": f"HOSP-{i}", "name": f"Hospital {i}", "location": node,
            "status": "open", "capabilities": caps, "available_beds": beds}


@pytest.fixture
def fleet():
    """A fleet with spare units so replacements exist."""
    return dict(
        ambulances=[amb(1, "B", ["ALS"]), amb(2, "A", ["ALS"]), amb(3, "D", ["ALS"]),
                    amb(4, "C", ["BLS"]), amb(5, "F", ["BLS"])],
        hospitals=[hosp(1, "B", ["TRAUMA"], 8), hosp(2, "D", [], 8), hosp(3, "A", ["TRAUMA"], 8)],
    )


@pytest.fixture
def controller(fleet):
    return ReplanningController(
        coordinator=CoordinatorAgent(),
        resource_agent=ResourceSearchAgent(**fleet),
    )


def start(controller, severe=1, non_severe=2, node="E"):
    return controller.start(model2_result_from_counts(severe, non_severe), node,
                            traffic_level=0.2)


def ids(update):
    return {d["ambulance_id"]: d["type"] for d in update.decision.dispatch_ambulances}


# ------------------------------------------------------------- GPS -> node map
def test_sample_incident_snaps_to_nearest_node():
    node, dist = nearest_node(28.687149, 77.214207)
    assert node == "B" and dist < 500


def test_node_exactly_at_coordinates():
    graph = create_synthetic_map()
    lat, lon = graph.nodes["F"]["lat"], graph.nodes["F"]["lon"]
    assert nearest_node(lat, lon, graph) == ("F", 0.0)


def test_out_of_area_location_rejected():
    with pytest.raises(ValueError, match="outside the synthetic map"):
        nearest_node(19.0760, 72.8777)      # Mumbai


def test_invalid_coordinates_rejected():
    with pytest.raises(ValueError):
        nearest_node(120.0, 10.0)


def test_report_without_location_rejected():
    with pytest.raises(ValueError):
        incident_node_from_report({"location": {}})


def test_real_sample_report_maps_to_a_node():
    import json
    from pathlib import Path
    report = json.loads(Path("output/crash2/json/accident_detection.json").read_text())
    node, _ = incident_node_from_report(report)
    assert node in "ABCDEF"


# ---------------------------------------------------------------------- Model 2
def test_model2_is_a_plain_import():
    from src.rescue_ai import severity_resource_demand as m2
    assert callable(m2.analyze_accident)


def test_counts_to_model2_matches_documented_rules():
    result = model2_result_from_counts(2, 1)
    assert result["incident_severity"] == "HIGH"
    assert result["resource_demand"]["ALS_ambulances"] == 2
    assert result["resource_demand"]["BLS_ambulances"] == 1
    assert model2_result_from_counts(3, 0)["incident_severity"] == "CRITICAL"
    assert model2_result_from_counts(0, 0)["incident_severity"] == "LOW"


# ------------------------------------------------------------ world isolation
def test_events_do_not_leak_into_shared_sample_data(controller):
    before = copy.deepcopy((AMBULANCES, HOSPITALS))
    start(controller)
    controller.handle(AmbulanceUnavailable("AMB-1"))
    controller.handle(HospitalFull("HOSP-1"))
    assert (AMBULANCES, HOSPITALS) == before


def test_road_block_and_clear_roundtrip():
    from src.rescue_ai.route_agent import RouteAgent
    agent = RouteAgent()
    before = agent.calculate_route("C", "E")
    agent.block_road("C", "E")
    assert agent.calculate_route("C", "E")["route"] != before["route"]
    assert agent.blocked_roads == [("C", "E")]
    agent.unblock_road("C", "E")
    assert agent.calculate_route("C", "E") == before


def test_blocking_nonexistent_road_rejected():
    from src.rescue_ai.route_agent import RouteAgent
    with pytest.raises(ValueError):
        RouteAgent().block_road("A", "E")


# ------------------------------------------------------------------ replanning
def test_initial_plan_is_feasible(controller):
    update = start(controller)
    assert update.revision == 0
    assert is_feasible(controller.state, update.decision)


def test_ambulance_failure_replaces_only_the_failed_unit(controller):
    """PDF example: A01 fails -> a replacement is found, A02 and the hospital stay."""
    first = start(controller)
    victim = sorted(ids(first))[0]
    kept = set(ids(first)) - {victim}

    update = controller.handle(AmbulanceUnavailable(victim))

    new = ids(update)
    assert victim not in new
    assert kept <= set(new)                          # nobody else reshuffled
    assert len(new) == len(ids(first))               # a replacement was found
    assert update.decision.unfilled_als == update.decision.unfilled_bls == 0
    assert update.static_plan_valid is False         # keeping the old plan would fail
    assert any("replaces" in c for c in update.changes)
    assert update.cost_replanned < update.cost_static_plan


def test_ambulance_failure_reruns_only_affected_components(controller):
    start(controller)
    update = controller.handle(AmbulanceUnavailable("AMB-1"))
    assert update.components_rerun == ["ambulance_search", "coordinator"]


def test_dependency_table(controller):
    start(controller)
    assert controller.handle(RoadBlocked("B", "D")).components_rerun == [
        "ambulance_search", "hospital_search", "coordinator"]
    assert controller.handle(HospitalCapacityChanged("HOSP-2", 5)).components_rerun == [
        "hospital_search", "coordinator"]
    assert controller.handle(FireDetected()).components_rerun == [
        "severity_demand", "coordinator"]
    assert controller.handle(RoadCleared("B", "D")).components_rerun == [
        "ambulance_search", "hospital_search", "coordinator"]


def test_hospital_full_moves_destination(controller):
    first = start(controller)
    old_hospital = first.decision.hospital["hospital_id"]
    update = controller.handle(HospitalFull(old_hospital))
    assert update.decision.hospital["hospital_id"] != old_hospital
    assert update.static_plan_valid is False
    assert any("Destination hospital changed" in c for c in update.changes)
    assert update.cost_replanned < update.cost_static_plan


def test_casualties_increase_raises_demand_and_priority(controller):
    first = start(controller, severe=1, non_severe=1)
    update = controller.handle(CasualtiesIncreased(additional_severe=2, additional_non_severe=4))
    assert update.decision.priority == "CRITICAL"
    assert len(ids(update)) > len(ids(first))
    assert set(ids(first)) <= set(ids(update))        # earlier units stay
    assert is_feasible(controller.state, update.decision)


def test_fire_adds_fire_unit_and_can_escalate(controller):
    start(controller, severe=0, non_severe=4)         # MEDIUM
    update = controller.handle(FireDetected())
    assert update.decision.fire_unit_required
    assert any("fire" in a.lower() for a in update.decision.response_actions)
    assert update.decision.priority in ("HIGH", "CRITICAL")


def test_road_blocked_keeps_valid_plan_feasible(controller):
    start(controller)
    update = controller.handle(RoadBlocked("B", "C"))
    assert is_feasible(controller.state, update.decision)


def test_total_failure_is_reported_not_hidden(controller):
    start(controller, severe=1, non_severe=0)
    for i in (1, 2, 3):
        update = controller.handle(AmbulanceUnavailable(f"AMB-{i}"))
    assert update.decision.unfilled_als == 1
    assert update.decision.needs_human_review
    assert any("shortfall" in r.lower() for r in update.decision.review_reasons)


def test_history_and_revisions(controller):
    start(controller)
    controller.handle(FireDetected())
    controller.handle(HospitalFull("HOSP-3"))
    assert [u.revision for u in controller.history] == [0, 1, 2]


# ------------------------------------------------------------- bad input
def test_unknown_ids_rejected(controller):
    start(controller)
    with pytest.raises(ValueError):
        controller.handle(AmbulanceUnavailable("AMB-999"))
    with pytest.raises(ValueError):
        controller.handle(HospitalFull("HOSP-999"))


def test_invalid_event_payloads_rejected(controller):
    start(controller)
    with pytest.raises(ValueError):
        controller.handle(CasualtiesIncreased(0, 0))
    with pytest.raises(ValueError):
        controller.handle(CasualtiesIncreased(-1, 2))
    with pytest.raises(ValueError):
        controller.handle(HospitalCapacityChanged("HOSP-1", -3))


def test_handle_before_start_rejected(controller):
    with pytest.raises(RuntimeError):
        controller.handle(FireDetected())


def test_failed_event_does_not_corrupt_state(controller):
    start(controller)
    before = controller.decision
    with pytest.raises(ValueError):
        controller.handle(AmbulanceUnavailable("AMB-999"))
    assert controller.decision is before


def test_parse_event_roundtrip_and_errors():
    event = parse_event({"type": "road_blocked", "node_a": "A", "node_b": "B"})
    assert event_to_dict(event) == {"type": "road_blocked", "node_a": "A", "node_b": "B"}
    with pytest.raises(ValueError):
        parse_event({"type": "meteor_strike"})
    with pytest.raises(ValueError):
        parse_event({"type": "road_blocked", "node_a": "A"})
    with pytest.raises(ValueError):
        parse_event({"nope": 1})
