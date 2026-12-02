"""
Feature encoding for the learned coordinator.

The coordinator is a *set* of three small models rather than one giant
fixed-width network, because the number of candidate ambulances / hospitals
varies per incident:

    priority model   : one row per incident
    ambulance scorer : one row per available ambulance  -> P(optimizer picks it)
    hospital scorer  : one row per feasible hospital    -> P(optimizer picks it)

Each candidate row carries incident-level context plus "relative" features
(rank, gap to the best option, gap to the cut-off ETA for its slot) so a tree
model can learn the trade-offs without seeing the whole candidate list.
"""

from __future__ import annotations

import numpy as np

from .schemas import SEV_INDEX, IncidentState

INCIDENT_FEATURES = [
    "severity_idx", "severe_patients", "non_severe_patients", "injured",
    "als_required", "bls_required", "paramedic_teams", "fire_reported",
    "traffic_level", "severity_uncertain", "n_ambulances", "n_als", "n_bls",
    "best_ambulance_eta", "n_feasible_hospitals",
]

AMBULANCE_FEATURES = INCIDENT_FEATURES + [
    "is_als", "eta", "rank_overall", "rank_in_kind", "eta_gap_best_overall",
    "eta_gap_best_in_kind", "rank_in_kind_minus_demand", "rank_overall_minus_slots",
    "eta_gap_slot_cutoff", "eta_gap_own_kind_cutoff", "als_cutoff_eta", "bls_cutoff_eta",
]

HOSPITAL_FEATURES = [
    "severity_idx", "injured", "severe_patients", "fire_reported", "traffic_level",
    "severity_uncertain", "patients", "n_feasible", "n_trauma", "best_eta",
    "best_trauma_eta", "eta", "trauma", "beds", "beds_minus_patients", "rank_eta",
    "eta_gap_best", "eta_gap_best_trauma", "is_closest", "is_closest_trauma",
    "traffic_adjusted_eta",
]

_FAR = 60.0   # stand-in ETA when no such unit exists


def incident_vector(state: IncidentState) -> list[float]:
    amb = state.available_ambulances()
    als = [a for a in amb if a.kind == "ALS"]
    als_req, bls_req = state.effective_demand()
    return [
        SEV_INDEX[state.severity], state.severe_patients, state.non_severe_patients,
        state.injured, als_req, bls_req, state.paramedic_teams,
        float(state.fire_reported), state.traffic_level, float(state.severity_uncertain),
        len(amb), len(als), len(amb) - len(als),
        min((a.eta_minutes for a in amb), default=_FAR),
        len(state.feasible_hospitals()),
    ]


def _kth_eta(etas: list[float], k: int) -> float:
    """ETA of the k-th best (1-based) unit, or _FAR if fewer than k exist."""
    if k <= 0:
        return 0.0
    etas = sorted(etas)
    return etas[k - 1] if len(etas) >= k else _FAR


def ambulance_matrix(state: IncidentState) -> tuple[list[str], np.ndarray]:
    amb = state.available_ambulances()
    if not amb:
        return [], np.empty((0, len(AMBULANCE_FEATURES)))

    ctx = incident_vector(state)
    als_req, bls_req = state.effective_demand()
    n_slots = als_req + bls_req

    by_eta = sorted(amb, key=lambda a: (a.eta_minutes, a.ambulance_id))
    rank_overall = {a.ambulance_id: i for i, a in enumerate(by_eta)}
    rank_kind: dict[str, int] = {}
    for kind in ("ALS", "BLS"):
        for i, a in enumerate([x for x in by_eta if x.kind == kind]):
            rank_kind[a.ambulance_id] = i

    best_overall = by_eta[0].eta_minutes
    best_kind = {
        k: min((a.eta_minutes for a in amb if a.kind == k), default=_FAR)
        for k in ("ALS", "BLS")
    }
    kind_etas = {k: [a.eta_minutes for a in amb if a.kind == k] for k in ("ALS", "BLS")}
    als_cutoff = _kth_eta(kind_etas["ALS"], als_req)
    bls_cutoff = _kth_eta(kind_etas["BLS"], bls_req)
    slot_cutoff = _kth_eta([a.eta_minutes for a in amb], n_slots)

    ids, rows = [], []
    for a in amb:
        is_als = a.kind == "ALS"
        own_req = als_req if is_als else bls_req
        own_cutoff = als_cutoff if is_als else bls_cutoff
        r_kind = rank_kind[a.ambulance_id]
        r_all = rank_overall[a.ambulance_id]
        rows.append(ctx + [
            float(is_als), a.eta_minutes, r_all, r_kind,
            a.eta_minutes - best_overall,
            a.eta_minutes - best_kind[a.kind],
            r_kind - own_req,
            r_all - n_slots,
            a.eta_minutes - slot_cutoff,
            a.eta_minutes - own_cutoff,
            als_cutoff, bls_cutoff,
        ])
        ids.append(a.ambulance_id)
    return ids, np.asarray(rows, dtype=float)


def hospital_matrix(state: IncidentState) -> tuple[list[str], np.ndarray]:
    hs = state.feasible_hospitals()
    if not hs:
        return [], np.empty((0, len(HOSPITAL_FEATURES)))

    patients = state.patients_to_transport
    by_eta = sorted(hs, key=lambda h: (h.eta_minutes, h.hospital_id))
    rank = {h.hospital_id: i for i, h in enumerate(by_eta)}
    trauma_etas = [h.eta_minutes for h in hs if h.trauma]
    best_eta = by_eta[0].eta_minutes
    best_trauma = min(trauma_etas) if trauma_etas else _FAR

    ids, rows = [], []
    for h in hs:
        rows.append([
            SEV_INDEX[state.severity], state.injured, state.severe_patients,
            float(state.fire_reported), state.traffic_level,
            float(state.severity_uncertain), patients, len(hs), len(trauma_etas),
            best_eta, best_trauma, h.eta_minutes, float(h.trauma),
            h.available_beds, h.available_beds - patients, rank[h.hospital_id],
            h.eta_minutes - best_eta, h.eta_minutes - best_trauma,
            float(rank[h.hospital_id] == 0),
            float(h.trauma and h.eta_minutes == best_trauma),
            h.eta_minutes * (1.0 + 0.5 * state.traffic_level),
        ])
        ids.append(h.hospital_id)
    return ids, np.asarray(rows, dtype=float)
