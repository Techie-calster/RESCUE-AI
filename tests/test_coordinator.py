import pytest

from src.rescue_ai.coordinator import (
    AmbulanceCandidate, CoordinatorAgent, CoordinatorModel,
    HospitalCandidate, IncidentState,
)
from src.rescue_ai.coordinator.evaluation import evaluate, is_feasible
from src.rescue_ai.coordinator.model import TrainingSet
from src.rescue_ai.coordinator.optimizer import solve, solve_assignment
from src.rescue_ai.coordinator.simulator import generate_states


def amb(i, kind, eta, available=True):
    return AmbulanceCandidate(f"A{i}", kind, eta, available)


def hosp(i, eta, trauma, beds, open_=True):
    return HospitalCandidate(f"H{i}", f"Hospital {i}", eta, trauma, beds, open_)


def make_state(**overrides):
    base = dict(
        severity="HIGH", severe_patients=1, non_severe_patients=2,
        als_required=1, bls_required=1,
        ambulances=[amb(1, "ALS", 8), amb(2, "ALS", 4), amb(3, "BLS", 6), amb(4, "BLS", 9)],
        hospitals=[hosp(1, 5, False, 6), hosp(2, 9, True, 6)],
    )
    base.update(overrides)
    return IncidentState(**base)


@pytest.fixture(scope="module")
def small_model():
    data = TrainingSet.from_states(generate_states(600, seed=1))
    return CoordinatorModel.fit(data, family="gradient_boosting", seed=1)


@pytest.fixture(scope="module")
def agent(small_model):
    return CoordinatorAgent(model=small_model)


# ------------------------------------------------------------------ validation
def test_invalid_severity_rejected():
    with pytest.raises(ValueError):
        make_state(severity="SEVERE").validate()


def test_duplicate_ambulance_ids_rejected():
    state = make_state(ambulances=[amb(1, "ALS", 5), amb(1, "BLS", 6)])
    with pytest.raises(ValueError):
        state.validate()


def test_negative_eta_rejected():
    with pytest.raises(ValueError):
        make_state(ambulances=[amb(1, "ALS", -1)]).validate()


# ------------------------------------------------------------------- optimizer
def test_optimizer_picks_fastest_als_for_als_slot():
    plan = solve(make_state())
    assert plan.ambulance_roles["A2"] == "ALS"          # 4 min beats 8 min


def test_bls_never_fills_als_slot():
    state = make_state(ambulances=[amb(1, "BLS", 2), amb(2, "BLS", 3)],
                       als_required=1, bls_required=0)
    result = solve_assignment(state)
    assert result.unfilled_als == 1
    assert "A1" not in result.roles or result.roles["A1"] == "BLS"


def test_als_may_cover_missing_bls():
    state = make_state(ambulances=[amb(1, "ALS", 4)], als_required=0, bls_required=1)
    assert solve_assignment(state).roles == {"A1": "BLS"}


def test_unavailable_ambulances_never_assigned():
    state = make_state(ambulances=[amb(1, "ALS", 1, available=False), amb(2, "ALS", 9)],
                       als_required=1, bls_required=0)
    assert set(solve(state).ambulance_roles) == {"A2"}


def test_critical_goes_to_trauma_even_if_farther():
    state = make_state(severity="CRITICAL")
    assert solve(state).hospital_id == "H2"


def test_closed_or_full_hospitals_excluded():
    state = make_state(hospitals=[hosp(1, 2, True, 0), hosp(2, 3, True, 5, open_=False),
                                  hosp(3, 20, False, 4)])
    assert solve(state).hospital_id == "H3"


def test_zero_demand_still_dispatches_one_unit():
    state = make_state(severity="LOW", severe_patients=0, non_severe_patients=0,
                       als_required=0, bls_required=0)
    assert len(solve(state).ambulance_roles) == 1


def test_priority_escalates_with_fire_and_uncertainty():
    base = make_state(severity="MEDIUM", severe_patients=0, als_required=0)
    assert solve(base).priority == "MEDIUM"
    assert solve(make_state(severity="MEDIUM", severe_patients=0, als_required=0,
                            fire_reported=True)).priority == "HIGH"
    assert solve(make_state(severity="MEDIUM", severe_patients=0, als_required=0,
                            severity_uncertain=True)).priority == "HIGH"


# ----------------------------------------------------------------------- agent
def test_fallback_without_model_is_flagged(tmp_path):
    agent = CoordinatorAgent(model_path=tmp_path / "missing.joblib")
    decision = agent.decide(make_state())
    assert decision.decision_source == "optimizer_fallback"
    assert decision.needs_human_review
    assert any("fallback" in r.lower() for r in decision.review_reasons)
    assert is_feasible(make_state(), decision)


def test_learned_decisions_are_always_feasible(agent):
    states = list(generate_states(300, seed=123))
    for state in states:
        decision = agent.decide(state)
        assert decision.decision_source == "learned"
        assert is_feasible(state, decision), state.incident_id


def test_learned_agent_tracks_optimizer(agent):
    metrics = evaluate(agent, generate_states(300, seed=321))
    # Loose bounds: small model, small data. Guards against regressions only.
    assert metrics["ambulance_jaccard"] > 0.9
    assert metrics["coordinator"]["mean_regret"] < metrics["nearest_unit_heuristic"]["mean_regret"]
    assert metrics["feasibility_rate"] == 1.0


def test_priority_never_below_upstream_severity(agent):
    for state in generate_states(200, seed=55):
        decision = agent.decide(state)
        order = ("LOW", "MEDIUM", "HIGH", "CRITICAL")
        assert order.index(decision.priority) >= order.index(state.severity)


def test_shortfall_is_reported_not_hidden(agent):
    state = make_state(ambulances=[amb(1, "BLS", 5)], als_required=2, bls_required=0)
    decision = agent.decide(state)
    assert decision.unfilled_als == 2
    assert decision.needs_human_review
    assert any("shortfall" in r.lower() for r in decision.review_reasons)


def test_no_hospital_available_is_escalated(agent):
    state = make_state(hospitals=[hosp(1, 3, True, 0)])
    decision = agent.decide(state)
    assert decision.hospital is None
    assert decision.needs_human_review
    assert any("hospital" in a.lower() for a in decision.response_actions)


def test_critical_safety_guard_overrides_non_trauma_choice(small_model):
    class NonTraumaBiased:
        """Wraps a real model but always prefers the non-trauma hospital."""
        def __init__(self, inner): self.inner = inner; self.meta = inner.meta
        def predict_priority(self, s): return "CRITICAL", 0.9
        def score_ambulances(self, s): return self.inner.score_ambulances(s)
        def score_hospitals(self, s):
            return {h.hospital_id: (0.9 if not h.trauma else 0.1) for h in s.feasible_hospitals()}

    agent = CoordinatorAgent(model=NonTraumaBiased(small_model))
    decision = agent.decide(make_state(severity="CRITICAL"))
    assert decision.hospital["trauma_capable"] is True
    assert decision.safety_overrides


def test_decision_is_json_serialisable(agent):
    import json
    json.dumps(agent.decide(make_state()).to_dict())


def test_model_save_load_roundtrip(small_model, tmp_path):
    path = tmp_path / "coord.joblib"
    small_model.save(path)
    loaded = CoordinatorModel.load(path)
    state = make_state()
    assert loaded.score_ambulances(state) == small_model.score_ambulances(state)
    assert loaded.predict_priority(state) == small_model.predict_priority(state)


# --------------------------------------------------------------------- adapter
def test_adapter_builds_state_from_model2_and_resource_agent(agent):
    from src.rescue_ai.coordinator.adapter import state_from_pipeline
    from src.rescue_ai.resource_search_agent import ResourceSearchAgent

    model2_result = {
        "status": "completed",
        "incident_severity": "HIGH",
        "incident_severity_uncertain": False,
        "patient_statistics": {"severe_wound_patients": 1, "non_severe_injured": 2},
        "resource_demand": {"ALS_ambulances": 1, "BLS_ambulances": 1,
                            "paramedic_teams": 1, "police_required": True},
    }
    state = state_from_pipeline(model2_result, "E", ResourceSearchAgent())
    state.validate()
    assert {a.kind for a in state.ambulances} == {"ALS", "BLS"}
    assert all(h.available_beds > 0 for h in state.hospitals)   # full hospital filtered upstream
    decision = agent.decide(state)
    assert is_feasible(state, decision)


def test_adapter_marks_unresolved_severity_as_uncertain():
    from src.rescue_ai.coordinator.adapter import state_from_pipeline
    from src.rescue_ai.resource_search_agent import ResourceSearchAgent

    state = state_from_pipeline(
        {"status": "accident_not_detected", "incident_severity": "NOT_DETECTED",
         "patient_statistics": {}, "resource_demand": {}},
        "A", ResourceSearchAgent(),
    )
    assert state.severity == "LOW" and state.severity_uncertain
