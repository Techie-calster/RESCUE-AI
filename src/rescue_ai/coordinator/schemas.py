"""
Data contracts for the RESCUE-AI Coordinator Agent.

IncidentState        -> everything the coordinator needs (input)
CoordinatorDecision  -> what the coordinator returns (output)

These are plain dataclasses so they are easy to build from the outputs of the
other agents (Model 2 severity/resource-demand JSON, Resource Search Agent,
Route Agent) and easy to serialise to JSON for the dashboard / API.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

SEVERITY_LEVELS = ("LOW", "MEDIUM", "HIGH", "CRITICAL")
SEV_INDEX = {name: i for i, name in enumerate(SEVERITY_LEVELS)}
AMBULANCE_KINDS = ("ALS", "BLS")

# If an incident has been reported but the upstream demand estimate is zero
# (e.g. nobody visibly injured, or injury status unknown), still send one unit.
# "Unknown does not mean uninjured" - same philosophy as Model 2.
MIN_AMBULANCES_PER_INCIDENT = 1


def effective_demand_counts(als: int, bls: int) -> tuple[int, int]:
    """Apply the minimum-response rule to raw (ALS, BLS) demand."""
    als, bls = max(0, int(als)), max(0, int(bls))
    if als + bls < MIN_AMBULANCES_PER_INCIDENT:
        bls += MIN_AMBULANCES_PER_INCIDENT - (als + bls)
    return als, bls


@dataclass(frozen=True)
class AmbulanceCandidate:
    ambulance_id: str
    kind: str                      # "ALS" or "BLS"
    eta_minutes: float             # ambulance -> incident
    available: bool = True
    location: Optional[str] = None


@dataclass(frozen=True)
class HospitalCandidate:
    hospital_id: str
    name: str
    eta_minutes: float             # incident -> hospital
    trauma: bool
    available_beds: int
    open: bool = True
    location: Optional[str] = None


@dataclass
class IncidentState:
    """Complete emergency state handed to the coordinator."""

    severity: str                              # LOW | MEDIUM | HIGH | CRITICAL
    severe_patients: int
    non_severe_patients: int
    als_required: int
    bls_required: int
    ambulances: list[AmbulanceCandidate]
    hospitals: list[HospitalCandidate]
    paramedic_teams: int = 0
    police_required: bool = True
    fire_reported: bool = False
    traffic_level: float = 0.0                 # 0 (clear) .. 1 (gridlock)
    severity_uncertain: bool = False           # upstream assessment incomplete
    incident_id: str = "INCIDENT"
    # Ambulances already dispatched in an earlier plan. During replanning they
    # are kept (if still available) and the coordinator only fills the gap, so
    # units already en route are not reshuffled needlessly.
    committed_ambulance_ids: frozenset = frozenset()
    # How far the Resource Search Agent had to look (5 -> 10 -> 15 km).
    ambulance_search_radius_km: Optional[float] = None
    hospital_search_radius_km: Optional[float] = None
    ambulance_search_expanded: bool = False
    hospital_search_expanded: bool = False
    ambulance_search_sufficient: bool = True
    hospital_search_sufficient: bool = True

    # ------------------------------------------------------------------ helpers
    @property
    def injured(self) -> int:
        return self.severe_patients + self.non_severe_patients

    @property
    def patients_to_transport(self) -> int:
        """Beds to plan for. At least 1 so a hospital is always pre-selected."""
        return max(1, self.injured)

    def available_ambulances(self) -> list[AmbulanceCandidate]:
        return [a for a in self.ambulances if a.available]

    def feasible_hospitals(self) -> list[HospitalCandidate]:
        return [h for h in self.hospitals if h.open and h.available_beds > 0]

    def effective_demand(self) -> tuple[int, int]:
        """(ALS slots, BLS slots) after applying the minimum-response rule."""
        return effective_demand_counts(self.als_required, self.bls_required)

    def validate(self) -> None:
        if self.severity not in SEV_INDEX:
            raise ValueError(
                f"severity must be one of {SEVERITY_LEVELS}, got {self.severity!r}"
            )
        for name in ("severe_patients", "non_severe_patients", "als_required",
                     "bls_required", "paramedic_teams"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
        if not 0.0 <= float(self.traffic_level) <= 1.0:
            raise ValueError("traffic_level must be between 0 and 1")

        seen: set[str] = set()
        for a in self.ambulances:
            if a.kind not in AMBULANCE_KINDS:
                raise ValueError(f"{a.ambulance_id}: kind must be ALS or BLS, got {a.kind!r}")
            if not math.isfinite(a.eta_minutes) or a.eta_minutes < 0:
                raise ValueError(f"{a.ambulance_id}: invalid ETA {a.eta_minutes!r}")
            if a.ambulance_id in seen:
                raise ValueError(f"duplicate ambulance_id {a.ambulance_id!r}")
            seen.add(a.ambulance_id)

        seen = set()
        for h in self.hospitals:
            if not math.isfinite(h.eta_minutes) or h.eta_minutes < 0:
                raise ValueError(f"{h.hospital_id}: invalid ETA {h.eta_minutes!r}")
            if h.hospital_id in seen:
                raise ValueError(f"duplicate hospital_id {h.hospital_id!r}")
            seen.add(h.hospital_id)


@dataclass
class CoordinatorDecision:
    incident_id: str
    priority: str
    dispatch_ambulances: list[dict[str, Any]]
    hospital: Optional[dict[str, Any]]
    unfilled_als: int
    unfilled_bls: int
    paramedic_teams: int
    police_required: bool
    fire_unit_required: bool
    response_actions: list[str]
    estimated_first_arrival_min: Optional[float]
    confidence: float
    needs_human_review: bool
    review_reasons: list[str]
    safety_overrides: list[str]
    decision_source: str                       # "learned" | "optimizer_fallback"
    # Where every patient goes. The first entry is the primary (learned) choice;
    # further entries appear when its beds cannot take everyone.
    hospital_allocation: list[dict[str, Any]] = field(default_factory=list)
    unplaced_patients: int = 0                 # patients with no bed anywhere
    search: dict[str, Any] = field(default_factory=dict)
    disclaimer: str = (
        "Decision-support output from a research prototype. Not validated for "
        "real emergency dispatch; a human dispatcher must confirm."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
