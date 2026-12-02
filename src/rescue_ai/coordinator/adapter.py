"""
Glue between the existing RESCUE-AI components and the Coordinator.

    incident report (GPS)  --nearest_node-->  road-network node
    Model 2 output (analyze_accident)  \
    ResourceSearchAgent candidates      >--> IncidentState --> CoordinatorAgent
    traffic / fire context             /

Nothing in the coordinator depends on this file; it only translates formats.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from .. import severity_resource_demand as _model2
from ..resource_search_agent import DEFAULT_SEARCH_RADII_KM
from ..synthetic_map import nearest_node
from .schemas import (
    AmbulanceCandidate, HospitalCandidate, IncidentState, effective_demand_counts,
)

# Model 2 labels that are not coordinator severities.
_UNRESOLVED_SEVERITY = {"NOT_DETECTED", "UNKNOWN", None}
# Model 2 statuses that mean the assessment is incomplete.
_INCOMPLETE_STATUS = {"partial", "incomplete", "invalid_input", "accident_not_detected",
                      "no_people_detected"}


def load_model2():
    """Return the Model 2 module (kept so older callers keep working)."""
    return _model2


# --------------------------------------------------------------------- location
def incident_node_from_report(report: dict[str, Any]) -> tuple[str, float]:
    """Map the GPS position in an incident report to a road-network node.

    Returns (node_id, snap_distance_m). Raises ValueError if the report has no
    usable coordinates or the location is outside the map.
    """
    location = report.get("location") or {}
    lat, lon = location.get("latitude"), location.get("longitude")
    if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
        raise ValueError("Incident report has no numeric location.latitude/longitude.")
    return nearest_node(float(lat), float(lon))


# ----------------------------------------------------------- Model 2 from counts
def model2_result_from_counts(
    severe: int,
    non_severe: int,
    *,
    unknown: int = 0,
    uncertain: bool = False,
    accident_detected: bool = True,
) -> dict[str, Any]:
    """Run Model 2's own severity + resource-demand rules on patient counts.

    Used when there is no vision JSON (API requests, replanning after new
    casualties are reported). Reuses Model 2's functions so the numbers match
    what Model 2 would produce.
    """
    if min(severe, non_severe, unknown) < 0:
        raise ValueError("Patient counts must be non-negative.")
    cfg = _model2.DEFAULT_CONFIG
    injured = severe + non_severe
    stats = {
        "total_people_detected": injured + unknown,
        "people_evaluated": injured,
        "total_injured": injured,
        "non_severe_injured": non_severe,
        "severe_wound_patients": severe,
        "unknown_injury_status": unknown,
    }
    complete = (unknown == 0) and not uncertain
    load = _model2.classify_casualty_load(injured, cfg)
    info = _model2.classify_incident_severity(stats, load, accident_detected, complete, cfg)
    demand = _model2.calculate_resource_demand(
        stats, info["severity"], load, accident_detected, cfg
    )
    return {
        "status": "completed" if complete else "partial",
        "accident_detected": accident_detected,
        "incident_severity": info["severity"],
        "incident_severity_uncertain": bool(info.get("uncertain", False)) or not complete,
        "casualty_load": load,
        "patient_statistics": stats,
        "resource_demand": {
            "ALS_ambulances": demand["ALS_ambulances"],
            "BLS_ambulances": demand["BLS_ambulances"],
            "paramedic_teams": demand["paramedic_teams"],
            "police_required": demand["police_required"],
            "fire_department": demand["fire_department"],
        },
        "severity_reasons": info["reasons"],
    }


# ------------------------------------------------------------ candidate search
def to_ambulance_candidate(a: dict[str, Any]) -> AmbulanceCandidate:
    return AmbulanceCandidate(
        ambulance_id=a["ambulance_id"],
        kind="ALS" if "ALS" in a["capabilities"] else "BLS",
        eta_minutes=float(a["eta_minutes"]),
        location=a.get("location"),
    )


def to_hospital_candidate(h: dict[str, Any]) -> HospitalCandidate:
    return HospitalCandidate(
        hospital_id=h["hospital_id"],
        name=h["name"],
        eta_minutes=float(h["eta_minutes"]),
        trauma="TRAUMA" in h["capabilities"],
        available_beds=int(h["available_beds"]),
        location=h.get("location"),
    )


def search_ambulances(resource_agent, incident_node: str) -> list[AmbulanceCandidate]:
    """All available ambulances, any distance (no capability filter)."""
    return [to_ambulance_candidate(a)
            for a in resource_agent.search_ambulances(incident_node, [])]


def search_hospitals(resource_agent, incident_node: str) -> list[HospitalCandidate]:
    """All open hospitals with free beds, any distance."""
    return [to_hospital_candidate(h)
            for h in resource_agent.search_hospitals(incident_node, [])]


@dataclass(frozen=True)
class SearchInfo:
    """What the radius search did (reported in the decision)."""
    radius_km: float
    expanded: bool          # had to go beyond the first radius
    sufficient: bool        # enough resources found within `radius_km`
    radii_tried_km: tuple


def ambulances_sufficient(candidates: list[AmbulanceCandidate], als_required: int,
                          bls_required: int) -> bool:
    """Enough units: the ALS needed, and enough units in total (ALS can cover BLS)."""
    als, bls = effective_demand_counts(als_required, bls_required)
    n_als = sum(c.kind == "ALS" for c in candidates)
    return n_als >= als and len(candidates) >= als + bls


def hospitals_sufficient(candidates: list[HospitalCandidate], patients: int,
                         severe: int) -> bool:
    """Enough beds for everyone, and a trauma hospital if anyone is severe."""
    if sum(c.available_beds for c in candidates) < max(1, patients):
        return False
    return severe == 0 or any(c.trauma for c in candidates)


def search_ambulances_with_radius(
    resource_agent, incident_node: str, als_required: int, bls_required: int,
    *, exclude_ids=None, radii_km=DEFAULT_SEARCH_RADII_KM,
) -> tuple[list[AmbulanceCandidate], SearchInfo]:
    """Radius-expanding ambulance search (5 -> 10 -> 15 km by default)."""
    found = resource_agent.search_ambulances_expanding(
        incident_node, [],
        lambda raw: ambulances_sufficient(
            [to_ambulance_candidate(a) for a in raw], als_required, bls_required),
        radii_km=radii_km, exclude_ids=exclude_ids,
    )
    return (
        [to_ambulance_candidate(a) for a in found["candidates"]],
        SearchInfo(found["radius_km"], found["radius_km"] > min(radii_km),
                   found["sufficient"], tuple(found["radii_tried_km"])),
    )


def search_hospitals_with_radius(
    resource_agent, incident_node: str, patients: int, severe: int,
    *, reserved_beds=None, radii_km=DEFAULT_SEARCH_RADII_KM,
) -> tuple[list[HospitalCandidate], SearchInfo]:
    """Radius-expanding hospital search (5 -> 10 -> 15 km by default)."""
    found = resource_agent.search_hospitals_expanding(
        incident_node, [],
        lambda raw: hospitals_sufficient(
            [to_hospital_candidate(h) for h in raw], patients, severe),
        radii_km=radii_km, reserved_beds=reserved_beds,
    )
    return (
        [to_hospital_candidate(h) for h in found["candidates"]],
        SearchInfo(found["radius_km"], found["radius_km"] > min(radii_km),
                   found["sufficient"], tuple(found["radii_tried_km"])),
    )


def demand_summary(model2_result: dict[str, Any]) -> tuple[int, int, int, int]:
    """(ALS slots, BLS slots, patients to transport, severe patients) with the
    minimum-response rule applied, straight from a Model 2 result."""
    stats = model2_result.get("patient_statistics", {})
    demand = model2_result.get("resource_demand", {})
    als, bls = effective_demand_counts(
        demand.get("ALS_ambulances", 0), demand.get("BLS_ambulances", 0))
    severe = int(stats.get("severe_wound_patients", 0))
    injured = severe + int(stats.get("non_severe_injured", 0))
    return als, bls, max(1, injured), severe


# ----------------------------------------------------------------- state build
def build_state(
    model2_result: dict[str, Any],
    ambulances: list[AmbulanceCandidate],
    hospitals: list[HospitalCandidate],
    *,
    incident_id: str = "INCIDENT",
    fire_reported: bool = False,
    traffic_level: float = 0.0,
    committed_ambulance_ids: frozenset = frozenset(),
    ambulance_search: Optional[SearchInfo] = None,
    hospital_search: Optional[SearchInfo] = None,
) -> IncidentState:
    severity = model2_result.get("incident_severity")
    uncertain = bool(model2_result.get("incident_severity_uncertain", False))
    if model2_result.get("status") in _INCOMPLETE_STATUS:
        uncertain = True
    if severity in _UNRESOLVED_SEVERITY:
        # An incident was still reported by an operator, so plan a minimum
        # response and flag the assessment as provisional.
        severity, uncertain = "LOW", True

    stats = model2_result.get("patient_statistics", {})
    demand = model2_result.get("resource_demand", {})
    return IncidentState(
        incident_id=incident_id,
        severity=severity,
        severity_uncertain=uncertain,
        severe_patients=int(stats.get("severe_wound_patients", 0)),
        non_severe_patients=int(stats.get("non_severe_injured", 0)),
        als_required=int(demand.get("ALS_ambulances", 0)),
        bls_required=int(demand.get("BLS_ambulances", 0)),
        paramedic_teams=int(demand.get("paramedic_teams", 0)),
        police_required=bool(demand.get("police_required", True)),
        fire_reported=fire_reported,
        traffic_level=traffic_level,
        ambulances=ambulances,
        hospitals=hospitals,
        committed_ambulance_ids=frozenset(committed_ambulance_ids),
        ambulance_search_radius_km=ambulance_search.radius_km if ambulance_search else None,
        hospital_search_radius_km=hospital_search.radius_km if hospital_search else None,
        ambulance_search_expanded=bool(ambulance_search and ambulance_search.expanded),
        hospital_search_expanded=bool(hospital_search and hospital_search.expanded),
        ambulance_search_sufficient=ambulance_search.sufficient if ambulance_search else True,
        hospital_search_sufficient=hospital_search.sufficient if hospital_search else True,
    )


def state_from_pipeline(
    model2_result: dict[str, Any],
    incident_node: str,
    resource_agent,
    *,
    fire_reported: bool = False,
    traffic_level: float = 0.0,
    incident_id: Optional[str] = None,
) -> IncidentState:
    """Build an IncidentState from Model 2's output and the Resource Search Agent.

    Args:
        model2_result: dict returned by Model 2's `analyze_accident(...)`.
        incident_node: road-network node of the incident. Get it from a GPS
            position with `incident_node_from_report` / `synthetic_map.nearest_node`.
        resource_agent: a `ResourceSearchAgent` instance. Searches start at 5 km
            and widen to 10 and 15 km until enough units / beds are found.
        fire_reported: from the operator form / vision agent (Model 2 itself
            does not assess fire).
        traffic_level: 0..1 road-condition estimate.
    """
    als, bls, patients, severe = demand_summary(model2_result)
    ambulances, amb_info = search_ambulances_with_radius(
        resource_agent, incident_node, als, bls)
    hospitals, hosp_info = search_hospitals_with_radius(
        resource_agent, incident_node, patients, severe)
    return build_state(
        model2_result, ambulances, hospitals,
        incident_id=incident_id or f"INC-{incident_node}",
        fire_reported=fire_reported,
        traffic_level=traffic_level,
        ambulance_search=amb_info,
        hospital_search=hosp_info,
    )
