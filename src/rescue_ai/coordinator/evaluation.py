"""
Evaluation of the Coordinator against the optimization baseline
(Phase 7 and Phase 10 of the project roadmap).

Metrics
-------
priority_accuracy / priority_macro_f1 : agreement with the optimizer's priority
ambulance_exact_match                 : same ambulance SET as the optimizer
ambulance_jaccard                     : mean overlap of ambulance sets
hospital_agreement                    : same hospital as the optimizer
mean_regret / p95_regret              : extra plan cost vs the optimizer
                                        (0 = as good as optimal under the cost
                                        function; this is the fairest measure,
                                        because several different plans can be
                                        equally good)
optimal_rate / within_10pct_rate      : share of plans with ~zero / <=10% regret
feasibility_rate                      : decisions that obey every hard rule
decision_ms_mean                      : mean time to produce one decision
"""

from __future__ import annotations

import time
from typing import Iterable, Optional

import numpy as np
from sklearn.metrics import f1_score

from .agent import CoordinatorAgent
from .optimizer import CostConfig, DEFAULT_COSTS, plan_cost, solve
from .schemas import SEV_INDEX, CoordinatorDecision, IncidentState


def is_feasible(state: IncidentState, decision: CoordinatorDecision) -> bool:
    avail = {a.ambulance_id for a in state.available_ambulances()}
    ids = [d["ambulance_id"] for d in decision.dispatch_ambulances]
    if len(ids) != len(set(ids)) or not set(ids) <= avail:
        return False
    als_req, bls_req = state.effective_demand()
    committed = len(set(ids) & set(state.committed_ambulance_ids))
    if len(ids) > als_req + bls_req + committed:
        return False
    feasible_h = {h.hospital_id: h for h in state.feasible_hospitals()}
    if decision.hospital is None:
        if feasible_h:
            return False
    elif decision.hospital["hospital_id"] not in feasible_h:
        return False
    if SEV_INDEX[decision.priority] < SEV_INDEX[state.severity]:
        return False
    if decision.priority == "CRITICAL" and decision.hospital is not None:
        if not decision.hospital["trauma_capable"] and any(
            h.trauma for h in feasible_h.values()
        ):
            return False
    return True


def nearest_feasible_heuristic(state: IncidentState) -> tuple[list[str], Optional[str]]:
    """Naive 'closest suitable unit' dispatcher used as a sanity baseline.

    ALS slots <- nearest ALS; BLS slots <- nearest BLS; hospital <- nearest
    open hospital with a free bed. Ignores trauma capability, ALS->BLS
    substitution, traffic and bed margins.
    """
    als_req, bls_req = state.effective_demand()
    amb = sorted(state.available_ambulances(), key=lambda a: (a.eta_minutes, a.ambulance_id))
    als = [a.ambulance_id for a in amb if a.kind == "ALS"][:als_req]
    bls = [a.ambulance_id for a in amb if a.kind == "BLS"][:bls_req]
    hospitals = sorted(
        state.feasible_hospitals(), key=lambda h: (h.eta_minutes, h.hospital_id)
    )
    return als + bls, (hospitals[0].hospital_id if hospitals else None)


def _regret_summary(regrets: np.ndarray, optimal: np.ndarray) -> dict:
    rel = regrets / np.maximum(optimal, 1e-6)
    return {
        "mean_regret": float(regrets.mean()),
        "p95_regret": float(np.percentile(regrets, 95)),
        "optimal_rate": float((regrets < 1e-6).mean()),
        "within_10pct_rate": float((rel <= 0.10).mean()),
    }


def evaluate(
    agent: CoordinatorAgent,
    states: Iterable[IncidentState],
    cfg: CostConfig = DEFAULT_COSTS,
) -> dict:
    states = list(states)
    true_pri, pred_pri = [], []
    exact, jaccard, hosp_agree, feasible = [], [], [], []
    regret, heur_regret, optimal_costs, times = [], [], [], []

    for state in states:
        teacher = solve(state, cfg)

        t0 = time.perf_counter()
        decision = agent.decide(state)
        times.append((time.perf_counter() - t0) * 1000)

        true_pri.append(teacher.priority)
        pred_pri.append(decision.priority)

        chosen = {d["ambulance_id"] for d in decision.dispatch_ambulances}
        want = teacher.ambulance_ids
        exact.append(chosen == want)
        union = chosen | want
        jaccard.append(1.0 if not union else len(chosen & want) / len(union))

        chosen_h = decision.hospital["hospital_id"] if decision.hospital else None
        hosp_agree.append(chosen_h == teacher.hospital_id)
        feasible.append(is_feasible(state, decision))

        optimal_costs.append(teacher.total_cost)
        regret.append(max(0.0, plan_cost(state, chosen, chosen_h, cfg) - teacher.total_cost))
        h_amb, h_hosp = nearest_feasible_heuristic(state)
        heur_regret.append(max(0.0, plan_cost(state, h_amb, h_hosp, cfg) - teacher.total_cost))

    optimal_costs = np.asarray(optimal_costs)
    return {
        "n_scenarios": len(states),
        "priority_accuracy": float(np.mean(np.asarray(true_pri) == np.asarray(pred_pri))),
        "priority_macro_f1": float(f1_score(true_pri, pred_pri, average="macro")),
        "ambulance_exact_match": float(np.mean(exact)),
        "ambulance_jaccard": float(np.mean(jaccard)),
        "hospital_agreement": float(np.mean(hosp_agree)),
        "feasibility_rate": float(np.mean(feasible)),
        "decision_ms_mean": float(np.mean(times)),
        "decision_ms_p95": float(np.percentile(times, 95)),
        "coordinator": _regret_summary(np.asarray(regret), optimal_costs),
        "nearest_unit_heuristic": _regret_summary(np.asarray(heur_regret), optimal_costs),
    }
