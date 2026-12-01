from helpers import amb, hosp, m2

from src.rescue_ai.coordinator import (
    AmbulanceCandidate, CoordinatorAgent, HospitalCandidate, IncidentState,
)
from src.rescue_ai.coordinator.allocation import allocate_patients
from src.rescue_ai.coordinator.replanning import ReplanningController
from src.rescue_ai.resource_search_agent import ResourceSearchAgent


def H(i, eta, trauma, beds):
    return HospitalCandidate(f"H{i}", f"Hospital {i}", eta, trauma, beds)


def state(severe, non_severe, hospitals, severity="HIGH"):
    return IncidentState(
        severity=severity, severe_patients=severe, non_severe_patients=non_severe,
        als_required=severe, bls_required=(non_severe + 1) // 2,
        ambulances=[AmbulanceCandidate("A1", "ALS", 4)], hospitals=hospitals)


def totals(entries):
    return sum(e["patients"] for e in entries)


def test_everyone_fits_in_primary():
    entries, unplaced = allocate_patients(state(1, 2, [H(1, 5, True, 6), H(2, 3, False, 6)]), "H1")
    assert [e["hospital_id"] for e in entries] == ["H1"]
    assert totals(entries) == 3 and unplaced == 0


def test_overflow_goes_to_next_hospital():
    entries, unplaced = allocate_patients(state(1, 4, [H(1, 5, True, 3), H(2, 3, False, 6)]), "H1")
    assert entries[0]["hospital_id"] == "H1" and entries[0]["patients"] == 3
    assert totals(entries) == 5 and unplaced == 0
    assert all(e["patients"] <= e["available_beds"] for e in entries)


def test_severe_patients_get_trauma_beds_first():
    # Primary has only 2 beds; the trauma hospital H3 is farther than non-trauma H2.
    hs = [H(1, 5, True, 2), H(2, 3, False, 10), H(3, 12, True, 10)]
    entries, unplaced = allocate_patients(state(3, 2, hs, severity="CRITICAL"), "H1")
    severe_at = {e["hospital_id"]: e["severe"] for e in entries}
    assert severe_at.get("H2", 0) == 0                 # no severe patient off-trauma
    assert sum(severe_at.values()) == 3 and unplaced == 0
    trauma_ids = {"H1", "H3"}
    assert all(e["hospital_id"] in trauma_ids for e in entries if e["severe"])


def test_non_severe_avoid_trauma_beds_when_alternatives_exist():
    hs = [H(1, 5, True, 1), H(2, 6, False, 10), H(3, 5, True, 10)]
    entries, _ = allocate_patients(state(1, 4, hs), "H1")
    # H1 is full with the severe patient; non-severe prefer H2 over trauma H3.
    mild = {e["hospital_id"]: e["non_severe"] for e in entries}
    assert mild.get("H2", 0) == 4 and mild.get("H3", 0) == 0


def test_not_enough_beds_anywhere_reports_unplaced():
    entries, unplaced = allocate_patients(state(2, 4, [H(1, 5, True, 2), H(2, 3, False, 1)]), "H1")
    assert totals(entries) == 3 and unplaced == 3
    assert totals(entries) + unplaced == 6


def test_no_hospitals_means_everyone_unplaced():
    entries, unplaced = allocate_patients(state(1, 1, []), None)
    assert entries == [] and unplaced == 2


def test_zero_injured_reserves_one_provisional_bed():
    entries, unplaced = allocate_patients(state(0, 0, [H(1, 5, True, 3)], "LOW"), "H1")
    assert totals(entries) == 1 and unplaced == 0


def test_decision_reports_split_and_flags_review():
    agent = CoordinatorAgent()
    st = IncidentState(
        severity="HIGH", severe_patients=1, non_severe_patients=4,
        als_required=1, bls_required=2,
        ambulances=[AmbulanceCandidate("A1", "ALS", 4), AmbulanceCandidate("A2", "BLS", 5),
                    AmbulanceCandidate("A3", "BLS", 6)],
        hospitals=[H(1, 5, True, 3), H(2, 6, False, 6)])
    d = agent.decide(st)
    assert len(d.hospital_allocation) == 2
    assert sum(e["patients"] for e in d.hospital_allocation) + d.unplaced_patients == 5
    assert any("split" in r.lower() for r in d.review_reasons)
    assert any("Confirm patient split" in a for a in d.response_actions)
    assert d.needs_human_review


def test_decision_reports_unplaced_patients():
    agent = CoordinatorAgent()
    st = state(2, 4, [H(1, 5, True, 2)])
    d = agent.decide(st)
    assert d.unplaced_patients == 4
    assert any("no available bed" in r for r in d.review_reasons)
    assert any("Find beds" in a for a in d.response_actions)


def test_replanning_hospital_full_reallocates_patients():
    agent = ResourceSearchAgent(
        ambulances=[amb(1, "B", ["ALS"]), amb(2, "A", ["ALS"]), amb(3, "C", ["BLS"])],
        hospitals=[hosp(1, "B", ["TRAUMA"], 2), hosp(2, "D", [], 6), hosp(3, "A", ["TRAUMA"], 3)])
    ctrl = ReplanningController(resource_agent=agent)
    first = ctrl.start(m2(1, 3), "E")
    assert len(first.decision.hospital_allocation) >= 1
    from src.rescue_ai.coordinator.replanning import HospitalCapacityChanged
    used = first.decision.hospital_allocation[0]["hospital_id"]
    update = ctrl.handle(HospitalCapacityChanged(used, 1))
    placed = sum(e["patients"] for e in update.decision.hospital_allocation)
    assert placed + update.decision.unplaced_patients == 4
    for e in update.decision.hospital_allocation:
        free = next(h for h in agent.hospitals if h["hospital_id"] == e["hospital_id"])
        assert e["patients"] <= free["available_beds"]
