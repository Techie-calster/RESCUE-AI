import pytest
from helpers import amb, hosp, m2

from src.rescue_ai.coordinator.adapter import (
    ambulances_sufficient, hospitals_sufficient, state_from_pipeline,
)
from src.rescue_ai.coordinator import AmbulanceCandidate, CoordinatorAgent, HospitalCandidate
from src.rescue_ai.coordinator.replanning import (
    CasualtiesIncreased, ReplanningController, RoadBlocked,
)
from src.rescue_ai.resource_search_agent import ResourceSearchAgent


def als_ids(res):
    return [c["ambulance_id"] for c in res["candidates"]]


def test_default_world_has_distant_units():
    agent = ResourceSearchAgent()
    near = agent.search_ambulances("E", [], max_distance_m=5000)
    far = agent.search_ambulances("E", [])
    assert {"AMB-105", "AMB-106"} <= {a["ambulance_id"] for a in far}
    assert not {"AMB-105", "AMB-106"} & {a["ambulance_id"] for a in near}


def test_search_stops_at_smallest_sufficient_radius():
    agent = ResourceSearchAgent()
    r5 = agent.search_ambulances_expanding("E", ["ALS"], lambda c: len(c) >= 2)
    assert r5["radius_km"] == 5.0 and r5["sufficient"] and r5["radii_tried_km"] == [5.0]
    r10 = agent.search_ambulances_expanding("E", ["ALS"], lambda c: len(c) >= 3)
    assert r10["radius_km"] == 10.0 and "AMB-105" in als_ids(r10)
    r15 = agent.search_ambulances_expanding("E", ["ALS"], lambda c: len(c) >= 4)
    assert r15["radius_km"] == 15.0 and r15["radii_tried_km"] == [5.0, 10.0, 15.0]
    assert "AMB-106" in als_ids(r15)


def test_insufficient_even_at_max_radius_is_reported():
    agent = ResourceSearchAgent()
    res = agent.search_ambulances_expanding("E", ["ALS"], lambda c: len(c) >= 99)
    assert res["sufficient"] is False and res["radius_km"] == 15.0
    assert len(res["candidates"]) == 4                 # returns what exists


def test_radius_is_road_distance_not_straight_line():
    agent = ResourceSearchAgent()
    agent.route_agent.block_road("D", "G")             # outlying places lose their road
    res = agent.search_ambulances("E", ["ALS"])
    assert not {"AMB-105", "AMB-106"} & set(als_ids({"candidates": res}))


def test_invalid_radii_rejected():
    agent = ResourceSearchAgent()
    with pytest.raises(ValueError):
        agent.search_ambulances_expanding("E", [], lambda c: True, radii_km=[])
    with pytest.raises(ValueError):
        agent.search_ambulances_expanding("E", [], lambda c: True, radii_km=[-1])


def test_exclude_and_only_filters():
    agent = ResourceSearchAgent()
    ids = {a["ambulance_id"] for a in agent.search_ambulances("E", [], exclude_ids={"AMB-101"})}
    assert "AMB-101" not in ids and "AMB-104" in ids
    only = agent.search_ambulances("E", [], only_ids={"AMB-101"})
    assert [a["ambulance_id"] for a in only] == ["AMB-101"]


def test_reserved_beds_reduce_availability():
    agent = ResourceSearchAgent()
    base = {h["hospital_id"]: h["available_beds"] for h in agent.search_hospitals("E", [])}
    held = agent.search_hospitals("E", [], reserved_beds={"HOSP-101": 2})
    assert {h["hospital_id"]: h["available_beds"] for h in held}["HOSP-101"] == base["HOSP-101"] - 2
    gone = agent.search_hospitals("E", [], reserved_beds={"HOSP-101": 99})
    assert "HOSP-101" not in {h["hospital_id"] for h in gone}


def test_hospital_search_expands_for_trauma_beds():
    agent = ResourceSearchAgent(
        ambulances=[amb(1, "B", ["ALS"])],
        hospitals=[hosp(1, "C", [], 5), hosp(2, "G", ["TRAUMA"], 8)])
    res = agent.search_hospitals_expanding(
        "E", [], lambda c: any("TRAUMA" in h["capabilities"] for h in c))
    assert res["radius_km"] == 10.0 and res["sufficient"]


def test_sufficiency_rules():
    A = lambda i, k: AmbulanceCandidate(f"A{i}", k, 5)
    assert ambulances_sufficient([A(1, "ALS"), A(2, "BLS")], 1, 1)
    assert not ambulances_sufficient([A(1, "BLS"), A(2, "BLS")], 1, 1)      # no ALS
    assert not ambulances_sufficient([A(1, "ALS")], 1, 1)                   # too few
    assert ambulances_sufficient([A(1, "ALS"), A(2, "ALS")], 1, 1)          # ALS can cover BLS
    Hh = lambda beds, tr: HospitalCandidate("H", "H", 5, tr, beds)
    assert hospitals_sufficient([Hh(5, False)], 3, 0)
    assert not hospitals_sufficient([Hh(2, True)], 3, 1)                    # not enough beds
    assert not hospitals_sufficient([Hh(9, False)], 3, 1)                   # severe, no trauma


def test_pipeline_uses_smallest_radius_when_enough_nearby():
    st = state_from_pipeline(m2(0, 2), "E", ResourceSearchAgent())
    assert st.ambulance_search_radius_km == 5.0 and not st.ambulance_search_expanded


def test_pipeline_widens_radius_and_decision_says_so():
    # 3 severe patients -> 3 ALS needed; only 2 ALS within 5 km of E.
    st = state_from_pipeline(m2(3, 0), "E", ResourceSearchAgent())
    assert st.ambulance_search_radius_km == 10.0 and st.ambulance_search_expanded
    d = CoordinatorAgent().decide(st)
    assert d.search["ambulance_radius_expanded"] and d.search["ambulance_radius_km"] == 10.0
    assert any("widened to 10 km" in a for a in d.response_actions)
    assert d.unfilled_als == 0 and len(d.dispatch_ambulances) == 3


def test_pipeline_reaches_15km_and_flags_when_still_short():
    st = state_from_pipeline(m2(5, 0), "E", ResourceSearchAgent())          # needs 5 ALS, 4 exist
    assert st.ambulance_search_radius_km == 15.0 and not st.ambulance_search_sufficient
    d = CoordinatorAgent().decide(st)
    assert d.unfilled_als == 1
    assert any("even within 15 km" in r for r in d.review_reasons)


def test_replanning_widens_search_when_casualties_grow():
    ctrl = ReplanningController(resource_agent=ResourceSearchAgent())
    first = ctrl.start(m2(1, 1), "E")
    assert first.decision.search["ambulance_radius_km"] == 5.0
    update = ctrl.handle(CasualtiesIncreased(additional_severe=2))
    assert update.decision.search["ambulance_radius_km"] == 10.0
    assert "ambulance_search" in update.components_rerun
    assert update.decision.unfilled_als == 0


def test_replanning_blocked_road_can_shrink_reach():
    ctrl = ReplanningController(resource_agent=ResourceSearchAgent())
    ctrl.start(m2(3, 0), "E")
    update = ctrl.handle(RoadBlocked("D", "G"))        # G and H become unreachable
    assert update.decision.unfilled_als >= 1
    assert not update.static_plan_valid
