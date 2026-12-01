"""
Emergency scenario simulator (Step 1 of the PDF's coordinator training recipe).

Generates random but plausible IncidentState objects. Casualty -> severity ->
resource-demand logic deliberately mirrors the rules in
`severity_resource_demand.py` (Model 2), so the coordinator is trained on
inputs that look like what Model 2 will actually send it.

Everything here is synthetic. Distributions are assumptions, not real
emergency-services statistics.
"""

from __future__ import annotations

import math
from typing import Iterator

import numpy as np

from .schemas import AmbulanceCandidate, HospitalCandidate, IncidentState


def model2_severity(severe: int, non_severe: int) -> str:
    """Same thresholds as Model 2's classify_incident_severity()."""
    injured = severe + non_severe
    if injured >= 10 or severe >= 3:
        return "CRITICAL"
    if severe in (1, 2) or non_severe >= 6:
        return "HIGH"
    if 3 <= injured <= 5:
        return "MEDIUM"
    return "LOW"


def model2_paramedic_teams(injured: int, severe: int, severity: str) -> int:
    triggered = severe > 0 or injured >= 10 or severity in ("HIGH", "CRITICAL")
    if not triggered:
        return 0
    return max(math.ceil(injured / 10), math.ceil(severe / 3), 1)


def _eta(rng: np.random.Generator) -> float:
    # Right-skewed: most units a few minutes away, a few much further.
    return round(float(rng.gamma(shape=3.0, scale=3.0) + 2.0), 2)


def generate_state(rng: np.random.Generator, index: int = 0) -> IncidentState:
    # --- casualties --------------------------------------------------------
    if rng.random() < 0.15:                      # large / multi-vehicle incident
        severe = int(min(rng.poisson(3.5), 12))
        non_severe = int(rng.poisson(6.0))
    else:                                        # typical collision
        severe = int(min(rng.poisson(0.9), 8))
        non_severe = int(rng.poisson(2.0))
    if rng.random() < 0.08:                      # nobody visibly injured
        severe, non_severe = 0, 0

    severity = model2_severity(severe, non_severe)
    injured = severe + non_severe

    # --- ambulances --------------------------------------------------------
    ambulances = []
    for i in range(int(rng.integers(2, 17))):
        ambulances.append(AmbulanceCandidate(
            ambulance_id=f"AMB-{i + 1:03d}",
            kind="ALS" if rng.random() < 0.5 else "BLS",
            eta_minutes=_eta(rng),
            available=bool(rng.random() < 0.92),
        ))

    # --- hospitals ---------------------------------------------------------
    hospitals = []
    for i in range(int(rng.integers(2, 8))):
        beds = 0 if rng.random() < 0.15 else int(rng.integers(1, 21))
        trauma = bool(rng.random() < 0.45)
        hospitals.append(HospitalCandidate(
            hospital_id=f"HOSP-{i + 1:03d}",
            name=f"{'Trauma' if trauma else 'Community'} Hospital {i + 1}",
            eta_minutes=_eta(rng),
            trauma=trauma,
            available_beds=beds,
            open=bool(rng.random() < 0.93),
        ))

    return IncidentState(
        incident_id=f"SIM-{index:06d}",
        severity=severity,
        severe_patients=severe,
        non_severe_patients=non_severe,
        als_required=severe,                               # 1 ALS per severe
        bls_required=math.ceil(non_severe / 2),            # 1 BLS per 2 non-severe
        paramedic_teams=model2_paramedic_teams(injured, severe, severity),
        police_required=True,
        fire_reported=bool(rng.random() < 0.12),
        traffic_level=round(float(rng.random()), 2),
        severity_uncertain=bool(rng.random() < 0.10),
        ambulances=ambulances,
        hospitals=hospitals,
    )


def generate_states(n: int, seed: int = 0) -> Iterator[IncidentState]:
    rng = np.random.default_rng(seed)
    for i in range(n):
        yield generate_state(rng, i)
