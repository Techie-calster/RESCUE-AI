
import os
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .route_agent import RouteAgent
from .resource_search_agent import ResourceSearchAgent
from .synthetic_map import nearest_node
from .coordinator import CoordinatorAgent
from .coordinator.adapter import (
    model2_result_from_counts,
    state_from_pipeline,
)
from .coordinator.operations import IncidentClosed, IncidentExists, UnknownIncident
from .coordinator.replanning import parse_event
from .coordinator.store import IncidentStore, PersistentOperations


app = FastAPI(
    title="RESCUE-AI Agent API",
    description=(
        "Prototype APIs for synthetic road routing "
        "and emergency resource search."
    ),
    version="0.1.0",
)

@app.get("/")
def home():
    return {
        "project": "RESCUE-AI",
        "message": "Emergency Response Coordination API",
        "status": "running",
        "documentation": "/docs"
    }

route_agent = RouteAgent()
resource_agent = ResourceSearchAgent()


class RouteRequest(BaseModel):
    origin: str = Field(min_length=1)
    destination: str = Field(min_length=1)


class ResourceSearchRequest(BaseModel):
    incident_location: str = Field(min_length=1)
    required_capabilities: list[str] = Field(default_factory=list)


class HospitalSearchRequest(BaseModel):
    incident_location: str = Field(min_length=1)
    required_capabilities: list[str] = Field(default_factory=list)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "RESCUE-AI Agent API",
        "map_type": "synthetic",
    }


@app.post("/agents/route")
def calculate_route(request: RouteRequest):
    try:
        return route_agent.calculate_route(
            request.origin,
            request.destination,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/agents/ambulances/search")
def search_ambulances(request: ResourceSearchRequest):
    try:
        return {
            "agent": "Resource Search Agent",
            "incident_location": request.incident_location,
            "ambulances": resource_agent.search_ambulances(
                request.incident_location,
                request.required_capabilities,
            ),
            "note": "Prototype recommendations only; no dispatch is performed.",
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/agents/hospitals/search")
def search_hospitals(request: HospitalSearchRequest):
    try:
        return {
            "agent": "Resource Search Agent",
            "incident_location": request.incident_location,
            "hospitals": resource_agent.search_hospitals(
                request.incident_location,
                request.required_capabilities,
            ),
            "note": "Prototype recommendations only; no dispatch is performed.",
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/agents/emergency/recommend")
def recommend_emergency_resources(
    request: ResourceSearchRequest,
):
    try:
        ambulances = resource_agent.search_ambulances(
            request.incident_location,
            request.required_capabilities,
        )

        hospitals = resource_agent.search_hospitals(
            request.incident_location,
            ["TRAUMA"],
        )

        return {
            "incident_location": request.incident_location,
            "map_type": "synthetic",
            "ambulance_candidates": ambulances,
            "hospital_candidates": hospitals,
            "coordinator_status": "awaiting_coordinator_decision",
            "dispatch_authorized": False,
            "note": (
                "Synthetic research prototype. These are candidate "
                "recommendations, not real emergency dispatch instructions."
            ),
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc


# --------------------------------------------------------------------------
# Coordinator Agent + event-driven replanning
# --------------------------------------------------------------------------
coordinator_agent = CoordinatorAgent()          # loads models/coordinator.joblib once

# All incidents share one world (ambulances, hospitals, roads) and are stored in
# a SQLite event log, so they survive restarts and several server processes can
# share one database. Set RESCUE_AI_DB to choose the file.
DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "rescue_ai.sqlite"


def configure_operations(db_path: str | os.PathLike | None = None) -> PersistentOperations:
    """(Re)open the incident store. Used at import and by tests."""
    global operations
    operations = PersistentOperations(
        IncidentStore(db_path or os.environ.get("RESCUE_AI_DB") or DEFAULT_DB_PATH),
        coordinator_agent,
    )
    return operations


operations: PersistentOperations = configure_operations()


def _http_error(exc: ValueError) -> HTTPException:
    if isinstance(exc, UnknownIncident):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, (IncidentExists, IncidentClosed)):
        return HTTPException(status_code=409, detail=str(exc))
    return HTTPException(status_code=422, detail=str(exc))


class CoordinatorIncidentRequest(BaseModel):
    """Describe an incident by a map node OR a GPS position, plus casualties
    (or a ready-made Model 2 result)."""

    incident_id: Optional[str] = None
    incident_location: Optional[str] = Field(
        default=None, description="Road-network node id, e.g. 'E'."
    )
    latitude: Optional[float] = Field(default=None, ge=-90, le=90)
    longitude: Optional[float] = Field(default=None, ge=-180, le=180)
    severe_patients: int = Field(default=0, ge=0)
    non_severe_patients: int = Field(default=0, ge=0)
    unknown_injury_status: int = Field(default=0, ge=0)
    fire_reported: bool = False
    traffic_level: float = Field(default=0.0, ge=0, le=1)
    model2_result: Optional[dict[str, Any]] = Field(
        default=None,
        description="Output of Model 2's analyze_accident(); overrides the patient counts.",
    )


def _resolve_incident(request: CoordinatorIncidentRequest):
    """Return (node, snap_distance_m or None, model2_result)."""
    snap = None
    if request.incident_location:
        node = request.incident_location
        if not route_agent.road_map.has_node(node):
            raise HTTPException(status_code=422, detail=f"Unknown map node: {node!r}")
    elif request.latitude is not None and request.longitude is not None:
        try:
            node, snap = nearest_node(request.latitude, request.longitude)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
    else:
        raise HTTPException(
            status_code=422,
            detail="Provide incident_location (node) or both latitude and longitude.",
        )

    if request.model2_result is not None:
        model2_result = request.model2_result
    else:
        model2_result = model2_result_from_counts(
            request.severe_patients,
            request.non_severe_patients,
            unknown=request.unknown_injury_status,
        )
    return node, snap, model2_result


def _model2_summary(model2_result: dict[str, Any]) -> dict[str, Any]:
    return {
        "incident_severity": model2_result.get("incident_severity"),
        "resource_demand": model2_result.get("resource_demand"),
    }


@app.post("/agents/coordinator/decide")
def coordinator_decide(request: CoordinatorIncidentRequest):
    """One-shot decision (stateless; no incident is stored)."""
    node, snap, model2_result = _resolve_incident(request)
    try:
        state = state_from_pipeline(
            model2_result, node, ResourceSearchAgent(),
            fire_reported=request.fire_reported,
            traffic_level=request.traffic_level,
            incident_id=request.incident_id or f"INC-{node}",
        )
        decision = coordinator_agent.decide(state)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {
        "incident_node": node,
        "snap_distance_m": snap,
        "model2": _model2_summary(model2_result),
        "decision": decision.to_dict(),
    }


def _plan_response(update, incident_id: str) -> dict[str, Any]:
    """Requested incident's plan, plus anything else the operation changed."""
    body = update.updates[incident_id].to_dict()
    body["other_incidents"] = {
        k: v.to_dict() for k, v in update.updates.items() if k != incident_id}
    body["reallocations"] = update.reallocations
    return body


@app.post("/agents/coordinator/incidents", status_code=201)
def open_incident(request: CoordinatorIncidentRequest):
    """Open an incident and get its initial plan.

    It plans from the resources not already held by other open incidents; if it
    still lacks ambulances, units may be reallocated from lower-priority
    incidents (reported under `reallocations`, flagged for human review).
    """
    node, snap, model2_result = _resolve_incident(request)
    try:
        update = operations.open_incident(
            model2_result, node, incident_id=request.incident_id,
            fire_reported=request.fire_reported, traffic_level=request.traffic_level,
        )
    except ValueError as exc:
        raise _http_error(exc)
    incident_id = next(iter(update.updates))        # the new incident is planned first
    body = {
        "incident_id": incident_id,
        "incident_node": node,
        "snap_distance_m": snap,
        "model2": _model2_summary(model2_result),
        "plan": update.updates[incident_id].to_dict(),
        "other_incidents": {
            k: v.to_dict() for k, v in update.updates.items() if k != incident_id},
        "reallocations": update.reallocations,
    }
    return body


@app.get("/agents/coordinator/incidents")
def list_incidents():
    """Every incident with its status and headline plan."""
    snap = operations.snapshot()
    return {"incidents": snap["incidents"]}


@app.post("/agents/coordinator/incidents/{incident_id}/events")
def send_incident_event(incident_id: str, event: dict[str, Any]):
    """Report a change and receive the updated plan for this incident.

    Incident events: casualties_increased, fire_detected.
    World events (also accepted here; they can change other incidents too, which
    come back under `other_incidents`): ambulance_unavailable, ambulance_available,
    road_blocked, road_cleared, hospital_full, hospital_capacity_changed.

    Examples: {"type": "ambulance_unavailable", "ambulance_id": "AMB-101"},
    {"type": "road_blocked", "node_a": "C", "node_b": "E"},
    {"type": "casualties_increased", "additional_severe": 1, "additional_non_severe": 2}.
    """
    try:
        update = operations.handle_event(parse_event(event), incident_id)
    except ValueError as exc:
        raise _http_error(exc)
    return _plan_response(update, incident_id)


@app.post("/agents/coordinator/events")
def send_world_event(event: dict[str, Any]):
    """Report a change to the shared world (no single incident addressed).

    Only incidents the change actually affects are replanned; the response lists
    each, plus any ambulance reallocations.
    """
    try:
        update = operations.handle_event(parse_event(event))
    except ValueError as exc:
        raise _http_error(exc)
    return update.to_dict()


@app.post("/agents/coordinator/incidents/{incident_id}/close")
def close_incident(incident_id: str):
    """Finish an incident: its ambulances and beds are released and waiting
    incidents are replanned in priority order."""
    try:
        update = operations.close_incident(incident_id)
    except ValueError as exc:
        raise _http_error(exc)
    return update.to_dict()


@app.get("/agents/coordinator/incidents/{incident_id}")
def get_incident(incident_id: str):
    """Current plan plus a short history of every replan."""
    try:
        controller = operations.get(incident_id)
    except ValueError as exc:
        raise _http_error(exc)
    return {
        "incident_id": incident_id,
        "status": "closed" if controller.closed else "open",
        "current_plan": controller.decision.to_dict(),
        "blocked_roads": controller.resource_agent.route_agent.blocked_roads,
        "history": [
            {
                "revision": u.revision,
                "event": u.event,
                "components_rerun": u.components_rerun,
                "changes": u.changes,
                "notes": u.notes,
                "replan_time_ms": u.replan_time_ms,
            }
            for u in controller.history
        ],
    }


@app.get("/agents/coordinator/incidents/{incident_id}/audit")
def get_incident_audit(incident_id: str):
    """The exact plans returned to operators at the time (from the database)."""
    rows = operations.audit(incident_id)
    if not rows:
        raise HTTPException(status_code=404, detail=f"No stored plans for {incident_id!r}.")
    return {"incident_id": incident_id, "plans": rows}


@app.get("/agents/coordinator/operations")
def operations_overview():
    """All incidents, which ambulances/beds each holds, blocked roads and the
    state of the database (including any replay warnings)."""
    return operations.snapshot()
