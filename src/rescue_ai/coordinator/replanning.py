"""
Event-driven Replanning Controller (PDF section 16, agent #7).

No LLM decides what to re-run: a fixed dependency table maps each event type to
the components that must be recomputed, and only those are executed.

    Event                  Components re-run (PDF)                 Here
    ---------------------  --------------------------------------  --------------------------------------
    AmbulanceUnavailable   Resource + Route + Coordinator          ambulance search (routes inside) + Coordinator
    RoadBlocked/Cleared    Route + Coordinator                     ambulance + hospital search (ETAs) + Coordinator
    HospitalFull/Capacity  Resource Search + Route + Coordinator   hospital search (routes inside) + Coordinator
    CasualtiesIncreased    Severity + Resource Demand + Coord.     Model 2 rules + both searches + Coordinator
    FireDetected           Severity + Resource Demand + Coord.     Model 2 rules + Coordinator

(In this codebase the Route Agent is called from inside the Resource Search
Agent, which is where candidate ETAs come from, so "re-run Route" means
re-running the relevant search. More casualties also re-run the searches,
because the needed number of units / beds - and so the search radius - changes.)

Continuity: ambulances already dispatched are kept as long as they remain
available and reachable; the coordinator only fills the gap. So when A01 breaks
down, A02 stays put and a replacement for A01 is chosen - it does not reshuffle
the whole plan.

Scope: a controller manages ONE incident. To run several incidents against the
same ambulances, hospitals and roads, give every controller the same
`resource_agent` and `ResourceLedger` - or just use `OperationsCenter`
(operations.py), which does that and adds priority-based reallocation.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Union

from ..resource_search_agent import DEFAULT_SEARCH_RADII_KM
from .adapter import (
    build_state, demand_summary, model2_result_from_counts,
    search_ambulances_with_radius, search_hospitals_with_radius,
)
from .agent import CoordinatorAgent
from .ledger import ResourceLedger
from .optimizer import DEFAULT_COSTS, CostConfig, plan_cost, solve_assignment
from .schemas import CoordinatorDecision, IncidentState


# ------------------------------------------------------------------------ events
@dataclass(frozen=True)
class AmbulanceUnavailable:
    ambulance_id: str


@dataclass(frozen=True)
class RoadBlocked:
    node_a: str
    node_b: str


@dataclass(frozen=True)
class RoadCleared:
    node_a: str
    node_b: str


@dataclass(frozen=True)
class HospitalFull:
    hospital_id: str


@dataclass(frozen=True)
class HospitalCapacityChanged:
    hospital_id: str
    available_beds: int


@dataclass(frozen=True)
class CasualtiesIncreased:
    additional_severe: int = 0
    additional_non_severe: int = 0


@dataclass(frozen=True)
class FireDetected:
    pass


@dataclass(frozen=True)
class AmbulanceAvailable:
    """A unit returns to service (repaired, shift started, finished a job)."""
    ambulance_id: str


# Internal events, raised by the OperationsCenter (not accepted from outside).
@dataclass(frozen=True)
class AmbulanceReallocated:
    """Units moved between incidents because a higher-priority one needed them."""
    ambulance_ids: tuple
    from_incident: str
    to_incident: str


@dataclass(frozen=True)
class ResourcesFreed:
    """Another incident closed, releasing ambulances and beds."""


Event = Union[
    AmbulanceUnavailable, AmbulanceAvailable, RoadBlocked, RoadCleared, HospitalFull,
    HospitalCapacityChanged, CasualtiesIncreased, FireDetected,
    AmbulanceReallocated, ResourcesFreed,
]

# Scope: incident events change one incident's facts; world events change the
# shared environment (and may matter to every open incident).
INCIDENT_EVENTS = (CasualtiesIncreased, FireDetected)
WORLD_EVENTS = (AmbulanceUnavailable, AmbulanceAvailable, RoadBlocked, RoadCleared,
                HospitalFull, HospitalCapacityChanged)

# Component names (reported back in every PlanUpdate).
SEVERITY_DEMAND = "severity_demand"
AMBULANCE_SEARCH = "ambulance_search"
HOSPITAL_SEARCH = "hospital_search"
COORDINATOR = "coordinator"
_ORDER = (SEVERITY_DEMAND, AMBULANCE_SEARCH, HOSPITAL_SEARCH, COORDINATOR)

DEPENDENCIES: dict[type, tuple[str, ...]] = {
    AmbulanceUnavailable: (AMBULANCE_SEARCH, COORDINATOR),
    AmbulanceAvailable: (AMBULANCE_SEARCH, COORDINATOR),
    AmbulanceReallocated: (AMBULANCE_SEARCH, COORDINATOR),
    ResourcesFreed: (AMBULANCE_SEARCH, HOSPITAL_SEARCH, COORDINATOR),
    RoadBlocked: (AMBULANCE_SEARCH, HOSPITAL_SEARCH, COORDINATOR),
    RoadCleared: (AMBULANCE_SEARCH, HOSPITAL_SEARCH, COORDINATOR),
    HospitalFull: (HOSPITAL_SEARCH, COORDINATOR),
    HospitalCapacityChanged: (HOSPITAL_SEARCH, COORDINATOR),
    CasualtiesIncreased: (SEVERITY_DEMAND, AMBULANCE_SEARCH, HOSPITAL_SEARCH, COORDINATOR),
    FireDetected: (SEVERITY_DEMAND, COORDINATOR),
}

_EVENT_TYPES: dict[str, type] = {
    "ambulance_unavailable": AmbulanceUnavailable,
    "ambulance_available": AmbulanceAvailable,
    "road_blocked": RoadBlocked,
    "road_cleared": RoadCleared,
    "hospital_full": HospitalFull,
    "hospital_capacity_changed": HospitalCapacityChanged,
    "casualties_increased": CasualtiesIncreased,
    "fire_detected": FireDetected,
}
_TYPE_NAMES = {cls: name for name, cls in _EVENT_TYPES.items()}
_TYPE_NAMES[AmbulanceReallocated] = "ambulance_reallocated"
_TYPE_NAMES[ResourcesFreed] = "resources_freed"


def parse_event(data: dict[str, Any]) -> Event:
    """Build an event from a JSON-style dict, e.g. {"type": "road_blocked", ...}."""
    if not isinstance(data, dict) or "type" not in data:
        raise ValueError("Event must be an object with a 'type' field.")
    kind = data["type"]
    if kind not in _EVENT_TYPES:
        raise ValueError(f"Unknown event type {kind!r}; expected one of {sorted(_EVENT_TYPES)}.")
    fields = {k: v for k, v in data.items() if k != "type"}
    try:
        return _EVENT_TYPES[kind](**fields)
    except TypeError as exc:
        raise ValueError(f"Bad fields for event {kind!r}: {exc}") from exc


def event_to_dict(event: Event) -> dict[str, Any]:
    return {"type": _TYPE_NAMES[type(event)], **asdict(event)}


# ----------------------------------------------------------------------- results
@dataclass
class PlanUpdate:
    incident_id: str
    revision: int                         # 0 = initial plan, then 1, 2, ...
    event: Optional[dict[str, Any]]
    components_rerun: list[str]
    decision: CoordinatorDecision
    changes: list[str]
    replan_time_ms: float
    # Comparison with simply keeping the previous plan ("static planning").
    static_plan_valid: Optional[bool] = None
    static_plan_issues: list[str] = field(default_factory=list)
    cost_static_plan: Optional[float] = None
    cost_replanned: Optional[float] = None
    notes: list[str] = field(default_factory=list)    # e.g. reallocations
    # The plan this update replaced (used to merge several replans of one
    # incident inside a single operation). Not part of the serialised form.
    baseline: Optional[CoordinatorDecision] = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("baseline", None)
        return data


# ------------------------------------------------------------ world-level changes
def apply_world_event(resource_agent, event: Event) -> None:
    """Apply a change to the shared environment (ambulances, hospitals, roads).

    Validates first, so a bad event changes nothing. Call exactly once per event,
    however many incidents are open.
    """
    if isinstance(event, (AmbulanceUnavailable, AmbulanceAvailable)):
        unit = _find(resource_agent.ambulances, "ambulance_id", event.ambulance_id,
                     "ambulance")
        unit["status"] = (
            "unavailable" if isinstance(event, AmbulanceUnavailable) else "available")
    elif isinstance(event, RoadBlocked):
        resource_agent.route_agent.block_road(event.node_a, event.node_b)
    elif isinstance(event, RoadCleared):
        resource_agent.route_agent.unblock_road(event.node_a, event.node_b)
    elif isinstance(event, HospitalFull):
        _find(resource_agent.hospitals, "hospital_id", event.hospital_id,
              "hospital")["available_beds"] = 0
    elif isinstance(event, HospitalCapacityChanged):
        if event.available_beds < 0:
            raise ValueError("available_beds must be non-negative.")
        _find(resource_agent.hospitals, "hospital_id", event.hospital_id,
              "hospital")["available_beds"] = int(event.available_beds)
    else:
        raise ValueError(f"{type(event).__name__} is not a world event.")


# -------------------------------------------------------------------- controller
class ReplanningController:
    def __init__(
        self,
        coordinator: Optional[CoordinatorAgent] = None,
        resource_agent=None,
        cost_config: CostConfig = DEFAULT_COSTS,
        ledger: Optional[ResourceLedger] = None,
        radii_km=DEFAULT_SEARCH_RADII_KM,
    ):
        if resource_agent is None:
            from ..resource_search_agent import ResourceSearchAgent
            resource_agent = ResourceSearchAgent()
        self.coordinator = coordinator or CoordinatorAgent()
        self.resource_agent = resource_agent
        self.cost_config = cost_config
        self.ledger = ledger                    # shared across incidents, or None
        self.radii_km = tuple(radii_km)

        self.incident_id = "INCIDENT"
        self.incident_node: Optional[str] = None
        self.fire_reported = False
        self.traffic_level = 0.0
        self.model2_result: dict[str, Any] = {}
        self.ambulances: list = []
        self.hospitals: list = []
        self.search_info: dict[str, Any] = {}
        self.decision: Optional[CoordinatorDecision] = None
        self.state: Optional[IncidentState] = None
        self.history: list[PlanUpdate] = []
        self.closed = False
        self._unknown = 0
        self._uncertain = False
        self._pending_counts: Optional[tuple[int, int]] = None

    # --------------------------------------------------------------------- start
    def start(
        self,
        model2_result: dict[str, Any],
        incident_node: str,
        *,
        incident_id: Optional[str] = None,
        fire_reported: bool = False,
        traffic_level: float = 0.0,
    ) -> PlanUpdate:
        """Produce the initial response plan for an incident."""
        t0 = time.perf_counter()
        if incident_node not in self.resource_agent.route_agent.road_map:
            raise ValueError(f"Unknown incident location: {incident_node}")
        self.incident_id = incident_id or f"INC-{incident_node}"
        self.incident_node = incident_node
        self.fire_reported = fire_reported
        self.traffic_level = traffic_level
        self.model2_result = model2_result
        stats = model2_result.get("patient_statistics", {})
        self._unknown = int(stats.get("unknown_injury_status", 0))
        self._uncertain = bool(model2_result.get("incident_severity_uncertain", False))
        self.history.clear()

        self._search_ambulances()
        self._search_hospitals()
        self.state = self._build_state(committed=frozenset())
        self.decision = self.coordinator.decide(self.state)
        self._commit_to_ledger()

        update = PlanUpdate(
            incident_id=self.incident_id, revision=0, event=None,
            components_rerun=list(_ORDER), decision=self.decision,
            changes=["Initial response plan."],
            replan_time_ms=_ms_since(t0),
            cost_replanned=self._cost(self.state, self.decision),
        )
        self.history.append(update)
        return update

    # -------------------------------------------------------------------- events
    def handle(self, event: Event) -> PlanUpdate:
        """Apply an event (world and/or incident effects) and replan.

        Convenience for a controller that owns its world. With several
        incidents, apply a world event ONCE (`apply_world_event`) and then call
        `replan` on each affected controller - OperationsCenter does this.
        """
        self._require_started()
        self.apply_event(event)
        return self.replan(event)

    def apply_event(self, event: Event) -> None:
        """Apply the event's effects (validates; raises ValueError, changing nothing)."""
        self._require_started()
        if isinstance(event, INCIDENT_EVENTS):
            self._apply_incident_event(event)
        elif isinstance(event, WORLD_EVENTS):
            apply_world_event(self.resource_agent, event)
        elif not isinstance(event, (AmbulanceReallocated, ResourcesFreed)):
            raise ValueError(f"Unsupported event {event!r}")

    def replan(self, event: Event) -> PlanUpdate:
        """Re-run only the components this event affects, then decide again."""
        self._require_started()
        t0 = time.perf_counter()
        old_decision = self.decision
        components = DEPENDENCIES[type(event)]

        executed: list[str] = []
        for component in _ORDER:
            if component not in components:
                continue
            if component == SEVERITY_DEMAND:
                self._rerun_severity_demand()
            elif component == AMBULANCE_SEARCH:
                self._search_ambulances()
            elif component == HOSPITAL_SEARCH:
                self._search_hospitals()
            elif component == COORDINATOR:
                committed = frozenset(
                    d["ambulance_id"] for d in old_decision.dispatch_ambulances
                )
                self.state = self._build_state(committed)
                self.decision = self.coordinator.decide(self.state)
                self._commit_to_ledger()
            executed.append(component)

        valid, issues, static_cost = self._assess_static_plan(old_decision, self.state)
        update = PlanUpdate(
            incident_id=self.incident_id,
            revision=len(self.history),
            event=event_to_dict(event),
            components_rerun=executed,
            decision=self.decision,
            changes=self._diff(old_decision, self.decision),
            replan_time_ms=_ms_since(t0),
            static_plan_valid=valid,
            static_plan_issues=issues,
            cost_static_plan=static_cost,
            cost_replanned=self._cost(self.state, self.decision),
            baseline=old_decision,
        )
        self.history.append(update)
        return update

    def close(self) -> None:
        """Incident finished: give back every ambulance and bed it held."""
        self.closed = True
        if self.ledger is not None:
            self.ledger.release(self.incident_id)

    def _require_started(self) -> None:
        if self.decision is None or self.state is None:
            raise RuntimeError("Call start() before handling events.")
        if self.closed:
            raise ValueError(f"Incident {self.incident_id!r} is closed.")

    # ------------------------------------------------------ incident-level effects
    def _apply_incident_event(self, event: Event) -> None:
        if isinstance(event, CasualtiesIncreased):
            if min(event.additional_severe, event.additional_non_severe) < 0:
                raise ValueError("Additional casualty counts must be non-negative.")
            if event.additional_severe + event.additional_non_severe == 0:
                raise ValueError("CasualtiesIncreased needs at least one additional casualty.")
            stats = self.model2_result["patient_statistics"]
            self._pending_counts = (
                int(stats["severe_wound_patients"]) + event.additional_severe,
                int(stats["non_severe_injured"]) + event.additional_non_severe,
            )
        elif isinstance(event, FireDetected):
            self.fire_reported = True

    # ------------------------------------------------------- component re-runs
    def _rerun_severity_demand(self) -> None:
        # Fire alone does not change Model 2's output (it has no fire rule); the
        # component is still re-run, as the dependency table requires, and the
        # fire flag reaches the coordinator through the state.
        counts = self._pending_counts
        if counts is None:
            stats = self.model2_result["patient_statistics"]
            counts = (int(stats["severe_wound_patients"]), int(stats["non_severe_injured"]))
        self._pending_counts = None
        self.model2_result = model2_result_from_counts(
            counts[0], counts[1], unknown=self._unknown, uncertain=self._uncertain,
        )

    def _search_ambulances(self) -> None:
        als, bls, _, _ = demand_summary(self.model2_result)
        exclude = (self.ledger.ambulances_held_by_others(self.incident_id)
                   if self.ledger else None)
        self.ambulances, self.search_info["ambulances"] = search_ambulances_with_radius(
            self.resource_agent, self.incident_node, als, bls,
            exclude_ids=exclude, radii_km=self.radii_km,
        )

    def _search_hospitals(self) -> None:
        _, _, patients, severe = demand_summary(self.model2_result)
        reserved = (self.ledger.beds_held_by_others(self.incident_id)
                    if self.ledger else None)
        self.hospitals, self.search_info["hospitals"] = search_hospitals_with_radius(
            self.resource_agent, self.incident_node, patients, severe,
            reserved_beds=reserved, radii_km=self.radii_km,
        )

    def _build_state(self, committed: frozenset) -> IncidentState:
        return build_state(
            self.model2_result, self.ambulances, self.hospitals,
            incident_id=self.incident_id, fire_reported=self.fire_reported,
            traffic_level=self.traffic_level, committed_ambulance_ids=committed,
            ambulance_search=self.search_info.get("ambulances"),
            hospital_search=self.search_info.get("hospitals"),
        )

    def _commit_to_ledger(self) -> None:
        if self.ledger is None:
            return
        self.ledger.commit(
            self.incident_id,
            [d["ambulance_id"] for d in self.decision.dispatch_ambulances],
            {e["hospital_id"]: e["patients"] for e in self.decision.hospital_allocation},
        )

    # ---------------------------------------------------------------- analysis
    def _cost(self, state: IncidentState, decision: CoordinatorDecision) -> float:
        ids = [d["ambulance_id"] for d in decision.dispatch_ambulances]
        hospital = decision.hospital["hospital_id"] if decision.hospital else None
        return round(plan_cost(state, ids, hospital, self.cost_config), 2)

    def _assess_static_plan(
        self, old: CoordinatorDecision, new_state: IncidentState
    ) -> tuple[bool, list[str], float]:
        """Would simply keeping the previous plan still work after this event?"""
        issues: list[str] = []
        available = {a.ambulance_id for a in new_state.available_ambulances()}
        old_ids = [d["ambulance_id"] for d in old.dispatch_ambulances]
        for amb_id in old_ids:
            if amb_id not in available:
                issues.append(f"{amb_id} is no longer available or reachable.")

        usable = [i for i in old_ids if i in available]
        coverage = solve_assignment(new_state, self.cost_config, restrict_to=usable)
        if coverage.unfilled_als or coverage.unfilled_bls:
            issues.append(
                f"Old plan leaves {coverage.unfilled_als} ALS and "
                f"{coverage.unfilled_bls} BLS slot(s) uncovered."
            )

        feasible = {h.hospital_id: h for h in new_state.feasible_hospitals()}
        old_alloc = old.hospital_allocation or (
            [{"hospital_id": old.hospital["hospital_id"], "patients": 0}]
            if old.hospital else [])
        for entry in old_alloc:
            hid = entry["hospital_id"]
            if hid not in feasible:
                issues.append(f"Hospital {hid} can no longer accept patients.")
            elif entry["patients"] > feasible[hid].available_beds:
                issues.append(
                    f"Hospital {hid} has {feasible[hid].available_beds} bed(s) but the "
                    f"old plan sends {entry['patients']} patient(s)."
                )
        hospital_id = old.hospital["hospital_id"] if old.hospital else None
        cost = round(plan_cost(new_state, usable, hospital_id, self.cost_config), 2)
        return (not issues), issues, cost

    @staticmethod
    def _diff(old: CoordinatorDecision, new: CoordinatorDecision) -> list[str]:
        changes: list[str] = []
        old_units = {d["ambulance_id"]: d for d in old.dispatch_ambulances}
        new_units = {d["ambulance_id"]: d for d in new.dispatch_ambulances}
        removed = [old_units[i] for i in sorted(old_units.keys() - new_units.keys())]
        added = [new_units[i] for i in sorted(new_units.keys() - old_units.keys())]

        for r in list(removed):                       # pair replacements of same type
            match = next((a for a in added if a["type"] == r["type"]), None)
            if match:
                changes.append(
                    f"{match['ambulance_id']} ({match['type']}, ETA "
                    f"{match['eta_minutes']:g} min) replaces {r['ambulance_id']}."
                )
                removed.remove(r)
                added.remove(match)
        for r in removed:
            changes.append(f"{r['ambulance_id']} removed from the plan.")
        for a in added:
            changes.append(
                f"{a['ambulance_id']} ({a['type']}, ETA {a['eta_minutes']:g} min) added."
            )

        old_h = old.hospital["hospital_id"] if old.hospital else None
        new_h = new.hospital["hospital_id"] if new.hospital else None
        if old_h != new_h:
            changes.append(f"Destination hospital changed: {old_h} -> {new_h}.")

        def alloc(d):
            return {e["hospital_id"]: e["patients"] for e in d.hospital_allocation}
        if old_h == new_h and alloc(old) != alloc(new):
            def fmt(a):
                return ", ".join(f"{h} x{n}" for h, n in sorted(a.items())) or "none"
            changes.append(f"Patient allocation changed: {fmt(alloc(old))} -> {fmt(alloc(new))}.")

        if old.priority != new.priority:
            changes.append(f"Priority changed: {old.priority} -> {new.priority}.")
        if (old.unfilled_als, old.unfilled_bls) != (new.unfilled_als, new.unfilled_bls):
            changes.append(
                f"Unfilled slots: ALS {old.unfilled_als}->{new.unfilled_als}, "
                f"BLS {old.unfilled_bls}->{new.unfilled_bls}."
            )
        if old.unplaced_patients != new.unplaced_patients:
            changes.append(
                f"Patients without a bed: {old.unplaced_patients} -> {new.unplaced_patients}.")
        if old.fire_unit_required != new.fire_unit_required:
            changes.append("Fire unit now required.")
        return changes or ["No change to the response plan."]


def _find(items: list[dict], key: str, value: str, label: str) -> dict:
    for item in items:
        if item[key] == value:
            return item
    raise ValueError(f"Unknown {label}: {value!r}")


def _ms_since(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 2)
