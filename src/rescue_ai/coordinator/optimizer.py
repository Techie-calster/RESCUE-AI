"""
Optimization baseline ("teacher") for the Coordinator.

The PDF's training recipe is:
    simulated emergency state -> optimization algorithm -> optimal decision
    -> supervised dataset -> trained coordinator.

This module is that optimization algorithm. It is also the benchmark the
trained coordinator is evaluated against (Phase 7 / Phase 10 of the roadmap).

Design
------
* Ambulances  : minimum-cost assignment of ambulances to "slots" (one slot per
                required ALS / BLS unit) solved exactly with the Hungarian
                algorithm (scipy.optimize.linear_sum_assignment).
                - ALS can fill a BLS slot (with an opportunity-cost penalty),
                  BLS can never fill an ALS slot.
                - A slot that cannot be filled costs `unfilled_slot_penalty`.
* Hospital    : argmin of a cost combining ETA (weighted by severity), a
                trauma-capability mismatch penalty, and bed shortfall.
* Priority    : severity, escalated by fire, mass-casualty size, slow response
                and incomplete upstream assessment.

IMPORTANT: "optimal" here means optimal *under this cost function*. The weights
below are project assumptions, not clinically validated values. The trained
coordinator can only ever be as good as these labels - tune them with domain
experts before drawing conclusions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from .schemas import (
    SEV_INDEX,
    SEVERITY_LEVELS,
    HospitalCandidate,
    IncidentState,
)

_BIG = 1e6


@dataclass(frozen=True)
class CostConfig:
    # Cost per minute of delay, by incident severity.
    severity_weight: dict = field(default_factory=lambda: {
        "LOW": 1.0, "MEDIUM": 1.5, "HIGH": 2.5, "CRITICAL": 4.0,
    })
    als_slot_multiplier: float = 1.5     # severe patients are more time-critical
    bls_slot_multiplier: float = 0.7
    als_for_bls_penalty: float = 6.0     # using scarce ALS where BLS would do
    unfilled_slot_penalty: float = 200.0

    # Hospital selection
    trauma_missing_penalty: dict = field(default_factory=lambda: {
        "LOW": 0.0, "MEDIUM": 4.0, "HIGH": 25.0,
        "CRITICAL": 500.0,               # effectively a hard rule
    })
    bed_shortfall_penalty: float = 8.0   # per bed short of patients_to_transport
    bed_margin_penalty: float = 1.5      # if fewer than 2 spare beds remain
    traffic_eta_inflation: float = 0.5   # hospital leg is longer-exposed to traffic
    no_hospital_penalty: float = 300.0
    # Used only when splitting patients across hospitals: mildly prefer keeping
    # trauma beds free for severe patients.
    trauma_bed_preservation_penalty: float = 3.0

    # Priority escalation
    slow_response_eta_min: float = 15.0
    mass_casualty_threshold: int = 10


DEFAULT_COSTS = CostConfig()


@dataclass
class Assignment:
    roles: dict[str, str]        # ambulance_id -> "ALS" | "BLS" (slot it fills)
    unfilled_als: int
    unfilled_bls: int
    cost: float


@dataclass
class OptimalPlan:
    ambulance_roles: dict[str, str]
    unfilled_als: int
    unfilled_bls: int
    hospital_id: Optional[str]
    priority: str
    ambulance_cost: float
    hospital_cost: float

    @property
    def total_cost(self) -> float:
        return self.ambulance_cost + self.hospital_cost

    @property
    def ambulance_ids(self) -> set[str]:
        return set(self.ambulance_roles)


# --------------------------------------------------------------------- ambulances
def solve_assignment(
    state: IncidentState,
    cfg: CostConfig = DEFAULT_COSTS,
    restrict_to: Optional[Iterable[str]] = None,
) -> Assignment:
    """Optimal slot assignment, optionally restricted to a subset of ambulances."""
    allowed = None if restrict_to is None else set(restrict_to)
    cands = [
        a for a in state.available_ambulances()
        if allowed is None or a.ambulance_id in allowed
    ]
    als_req, bls_req = state.effective_demand()
    slots = ["ALS"] * als_req + ["BLS"] * bls_req
    n_slots, n_cands = len(slots), len(cands)
    if n_slots == 0:
        return Assignment({}, 0, 0, 0.0)

    w = cfg.severity_weight[state.severity]
    # Columns: real ambulances, then one dummy "unfilled" column per slot.
    cost = np.full((n_slots, n_cands + n_slots), _BIG)
    for i, slot in enumerate(slots):
        for j, amb in enumerate(cands):
            if slot == "ALS":
                if amb.kind == "ALS":
                    cost[i, j] = w * cfg.als_slot_multiplier * amb.eta_minutes
            else:
                c = w * cfg.bls_slot_multiplier * amb.eta_minutes
                if amb.kind == "ALS":
                    c += cfg.als_for_bls_penalty
                cost[i, j] = c
        cost[i, n_cands:] = cfg.unfilled_slot_penalty

    rows, cols = linear_sum_assignment(cost)
    roles: dict[str, str] = {}
    unfilled = {"ALS": 0, "BLS": 0}
    total = 0.0
    for i, j in zip(rows, cols):
        total += float(cost[i, j])
        if j < n_cands:
            roles[cands[j].ambulance_id] = slots[i]
        else:
            unfilled[slots[i]] += 1
    return Assignment(roles, unfilled["ALS"], unfilled["BLS"], total)


# ---------------------------------------------------------------------- hospitals
def hospital_cost(
    state: IncidentState, hospital: HospitalCandidate, cfg: CostConfig = DEFAULT_COSTS
) -> float:
    w = cfg.severity_weight[state.severity]
    eta = hospital.eta_minutes * (1.0 + cfg.traffic_eta_inflation * state.traffic_level)
    cost = w * eta
    if not hospital.trauma:
        cost += cfg.trauma_missing_penalty[state.severity]
    patients = state.patients_to_transport
    shortfall = max(0, patients - hospital.available_beds)
    cost += cfg.bed_shortfall_penalty * shortfall
    if shortfall == 0 and hospital.available_beds - patients < 2:
        cost += cfg.bed_margin_penalty
    return cost


def best_hospital(
    state: IncidentState, cfg: CostConfig = DEFAULT_COSTS
) -> tuple[Optional[str], float]:
    feasible = state.feasible_hospitals()
    if not feasible:
        return None, cfg.no_hospital_penalty
    scored = sorted(
        ((hospital_cost(state, h, cfg), h.hospital_id) for h in feasible)
    )
    return scored[0][1], scored[0][0]


# ----------------------------------------------------------------------- priority
def target_priority(state: IncidentState, cfg: CostConfig = DEFAULT_COSTS) -> str:
    level = SEV_INDEX[state.severity]
    if state.fire_reported and level >= SEV_INDEX["MEDIUM"]:
        level += 1
    if state.injured >= cfg.mass_casualty_threshold:
        level = SEV_INDEX["CRITICAL"]
    amb = state.available_ambulances()
    best_eta = min((a.eta_minutes for a in amb), default=float("inf"))
    if level >= SEV_INDEX["HIGH"] and best_eta > cfg.slow_response_eta_min:
        level += 1
    if state.severity_uncertain:
        level += 1
    return SEVERITY_LEVELS[min(level, len(SEVERITY_LEVELS) - 1)]


# -------------------------------------------------------------------- full plans
def solve(state: IncidentState, cfg: CostConfig = DEFAULT_COSTS) -> OptimalPlan:
    state.validate()
    assignment = solve_assignment(state, cfg)
    hospital_id, h_cost = best_hospital(state, cfg)
    return OptimalPlan(
        ambulance_roles=assignment.roles,
        unfilled_als=assignment.unfilled_als,
        unfilled_bls=assignment.unfilled_bls,
        hospital_id=hospital_id,
        priority=target_priority(state, cfg),
        ambulance_cost=assignment.cost,
        hospital_cost=h_cost,
    )


def plan_cost(
    state: IncidentState,
    ambulance_ids: Iterable[str],
    hospital_id: Optional[str],
    cfg: CostConfig = DEFAULT_COSTS,
) -> float:
    """Cost of an arbitrary plan under the same objective the teacher minimises."""
    amb_cost = solve_assignment(state, cfg, restrict_to=ambulance_ids).cost
    if hospital_id is None:
        return amb_cost + cfg.no_hospital_penalty
    by_id = {h.hospital_id: h for h in state.feasible_hospitals()}
    if hospital_id not in by_id:
        return amb_cost + cfg.no_hospital_penalty * 2  # infeasible choice
    return amb_cost + hospital_cost(state, by_id[hospital_id], cfg)
