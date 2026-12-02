"""
OperationsCenter: several simultaneous incidents sharing one world.

All incidents use the same ambulances, hospitals and road network. A shared
ResourceLedger records which incident holds which ambulance and which beds, so
no unit or bed is ever promised twice.

Policy (all decision-support; a human dispatcher confirms):

* First come, first served among incidents of equal priority.
* Each incident plans from what is free, plus what it already holds.
* If an incident still has an unfilled ambulance slot, units may be moved from
  a strictly LOWER-priority incident (see PreemptionPolicy). Defaults are
  conservative: incidents at HIGH or CRITICAL are never raided, and a donor
  always keeps at least one unit. Every move is reported and flagged for human
  review on both incidents; the donor then replans (and may backfill).
* Beds are never taken from another incident. Patients are split across
  hospitals instead, and any without a bed are reported.
* Closing an incident releases its units and beds; incidents with shortfalls
  are replanned in priority order.
* World events (road blocked, hospital full, ambulance down/up...) are applied
  once and only the incidents they affect replan, highest priority first.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Optional

from ..resource_search_agent import DEFAULT_SEARCH_RADII_KM
from .adapter import to_ambulance_candidate
from .agent import CoordinatorAgent
from .ledger import ResourceLedger
from .optimizer import DEFAULT_COSTS, CostConfig, solve_assignment
from .replanning import (
    INCIDENT_EVENTS, WORLD_EVENTS, AmbulanceAvailable, AmbulanceReallocated,
    AmbulanceUnavailable, Event, HospitalCapacityChanged, HospitalFull, PlanUpdate,
    ReplanningController, ResourcesFreed, RoadBlocked, RoadCleared,
    apply_world_event, event_to_dict,
)
from .schemas import SEV_INDEX

MAX_CHAIN_DEPTH = 5


class UnknownIncident(ValueError):
    """No incident with that id."""


class IncidentExists(ValueError):
    """An incident with that id was already opened (open or closed)."""


class IncidentClosed(ValueError):
    """The incident was closed and accepts no more changes."""


@dataclass(frozen=True)
class PreemptionPolicy:
    enabled: bool = True
    min_priority_gap: int = 1          # donor must be at least this many levels lower
    protect_priority: str = "HIGH"     # incidents at/above this priority never donate
    keep_minimum_units: int = 1        # a donor is never left with fewer units


@dataclass
class OperationsUpdate:
    scope: str                          # "open" | "incident" | "world" | "close"
    event: Optional[dict[str, Any]]
    updates: dict[str, PlanUpdate]      # latest plan update per incident touched
    reallocations: list[dict[str, Any]] = field(default_factory=list)
    unaffected: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "event": self.event,
            "updates": {k: v.to_dict() for k, v in self.updates.items()},
            "reallocations": self.reallocations,
            "unaffected": self.unaffected,
        }


class OperationsCenter:
    def __init__(
        self,
        coordinator: Optional[CoordinatorAgent] = None,
        resource_agent=None,
        cost_config: CostConfig = DEFAULT_COSTS,
        policy: PreemptionPolicy = PreemptionPolicy(),
        radii_km=DEFAULT_SEARCH_RADII_KM,
    ):
        if resource_agent is None:
            from ..resource_search_agent import ResourceSearchAgent
            resource_agent = ResourceSearchAgent()
        self.coordinator = coordinator or CoordinatorAgent()
        self.resource_agent = resource_agent
        self.cost_config = cost_config
        self.policy = policy
        self.radii_km = tuple(radii_km)
        self.ledger = ResourceLedger()
        self.controllers: dict[str, ReplanningController] = {}   # open and closed
        self._order: dict[str, int] = {}

    # ------------------------------------------------------------------ queries
    def open_controllers(self) -> list[ReplanningController]:
        return [c for c in self.controllers.values() if not c.closed]

    def get(self, incident_id: str) -> ReplanningController:
        if incident_id not in self.controllers:
            raise UnknownIncident(f"Unknown incident {incident_id!r}.")
        return self.controllers[incident_id]

    def _require_open(self, incident_id: Optional[str]) -> ReplanningController:
        if not incident_id:
            raise ValueError("This event needs an incident_id.")
        ctrl = self.get(incident_id)
        if ctrl.closed:
            raise IncidentClosed(f"Incident {incident_id!r} is closed.")
        return ctrl

    def _by_priority(self, controllers) -> list[ReplanningController]:
        return sorted(
            controllers,
            key=lambda c: (-SEV_INDEX[c.decision.priority], self._order[c.incident_id]),
        )

    @staticmethod
    def _short(ctrl: ReplanningController) -> bool:
        d, s = ctrl.decision, ctrl.state
        return bool(
            d.unfilled_als or d.unfilled_bls or d.unplaced_patients
            or not s.ambulance_search_sufficient or not s.hospital_search_sufficient
        )

    def snapshot(self) -> dict[str, Any]:
        incidents = []
        for c in self.controllers.values():
            d = c.decision
            incidents.append({
                "incident_id": c.incident_id,
                "status": "closed" if c.closed else "open",
                "node": c.incident_node,
                "severity": c.state.severity,
                "priority": d.priority,
                "ambulances": [u["ambulance_id"] for u in d.dispatch_ambulances],
                "hospital_allocation": d.hospital_allocation,
                "unfilled_als": d.unfilled_als,
                "unfilled_bls": d.unfilled_bls,
                "unplaced_patients": d.unplaced_patients,
                "revision": c.history[-1].revision,
            })
        return {
            "incidents": incidents,
            "ledger": self.ledger.snapshot(),
            "blocked_roads": self.resource_agent.route_agent.blocked_roads,
        }

    # ------------------------------------------------------------------- open
    def open_incident(
        self,
        model2_result: dict[str, Any],
        incident_node: str,
        *,
        incident_id: Optional[str] = None,
        fire_reported: bool = False,
        traffic_level: float = 0.0,
    ) -> OperationsUpdate:
        incident_id = incident_id or f"INC-{incident_node}-{len(self.controllers) + 1}"
        if incident_id in self.controllers:
            raise IncidentExists(f"Incident {incident_id!r} already exists.")
        ctrl = ReplanningController(
            self.coordinator, self.resource_agent, self.cost_config,
            ledger=self.ledger, radii_km=self.radii_km,
        )
        update = ctrl.start(
            model2_result, incident_node, incident_id=incident_id,
            fire_reported=fire_reported, traffic_level=traffic_level,
        )
        self.controllers[incident_id] = ctrl
        self._order[incident_id] = len(self._order)

        updates = {incident_id: update}
        reallocs: list[dict] = []
        self._resolve_shortfall(ctrl, updates, reallocs)
        return OperationsUpdate("open", None, updates, reallocs,
                                self._unaffected(updates))

    # ----------------------------------------------------------------- events
    def handle_event(self, event: Event, incident_id: Optional[str] = None) -> OperationsUpdate:
        """Apply an environment/incident change and replan what it affects.

        Incident events (casualties, fire) need `incident_id`. World events
        affect the shared environment; `incident_id`, if given, is always
        included in the replanned set so the caller gets its plan back.
        """
        if not isinstance(event, INCIDENT_EVENTS + WORLD_EVENTS):
            raise ValueError(f"{type(event).__name__} cannot be sent from outside.")

        updates: dict[str, PlanUpdate] = {}
        reallocs: list[dict] = []

        if isinstance(event, INCIDENT_EVENTS):
            ctrl = self._require_open(incident_id)
            ctrl.apply_event(event)
            self._record(updates, ctrl, ctrl.replan(event))
            self._resolve_shortfall(ctrl, updates, reallocs)
            return OperationsUpdate("incident", event_to_dict(event), updates, reallocs,
                                    self._unaffected(updates))

        if incident_id is not None:
            self._require_open(incident_id)
        affected = self._affected(event)           # judged on the pre-event plans
        if incident_id is not None:
            affected.add(incident_id)
        apply_world_event(self.resource_agent, event)   # validates, applied once
        for ctrl in self._by_priority(self.controllers[i] for i in affected):
            if ctrl.closed:
                continue
            self._record(updates, ctrl, ctrl.replan(event))
            self._resolve_shortfall(ctrl, updates, reallocs)
        return OperationsUpdate("world", event_to_dict(event), updates, reallocs,
                                self._unaffected(updates))

    def _affected(self, event: Event) -> set[str]:
        open_ctrls = self.open_controllers()
        if isinstance(event, AmbulanceUnavailable):
            owner = self.ledger.owner_of(event.ambulance_id)
            return {owner} if owner else set()
        if isinstance(event, AmbulanceAvailable):
            return {c.incident_id for c in open_ctrls if self._short(c)}
        if isinstance(event, (RoadBlocked, RoadCleared)):
            return {c.incident_id for c in open_ctrls}
        if isinstance(event, (HospitalFull, HospitalCapacityChanged)):
            hid = event.hospital_id
            users = {c.incident_id for c in open_ctrls
                     if any(e["hospital_id"] == hid for e in c.decision.hospital_allocation)}
            if isinstance(event, HospitalCapacityChanged):
                users |= {c.incident_id for c in open_ctrls if self._short(c)}
            return users
        return set()

    def _record(self, updates: dict, ctrl: ReplanningController, new: PlanUpdate) -> None:
        """Store `new` as this incident's update for the operation, merging with an
        earlier one so the caller sees the original trigger and the NET change
        (plan before the operation vs. plan after) instead of only the last step."""
        prev = updates.get(ctrl.incident_id)
        if prev is None:
            updates[ctrl.incident_id] = new
            return
        components = list(dict.fromkeys(prev.components_rerun + new.components_rerun))
        base = prev.baseline
        if base is not None:
            changes = ctrl._diff(base, new.decision)
            valid, issues, static_cost = ctrl._assess_static_plan(base, ctrl.state)
        else:                                   # incident opened in this operation
            extra = [c for c in new.changes if not c.startswith("No change")]
            changes = prev.changes + extra
            valid, issues, static_cost = (
                new.static_plan_valid, new.static_plan_issues, new.cost_static_plan)
        updates[ctrl.incident_id] = PlanUpdate(
            incident_id=ctrl.incident_id, revision=new.revision, event=prev.event,
            components_rerun=components, decision=new.decision, changes=changes,
            replan_time_ms=round(prev.replan_time_ms + new.replan_time_ms, 2),
            static_plan_valid=valid, static_plan_issues=issues,
            cost_static_plan=static_cost, cost_replanned=new.cost_replanned,
            notes=prev.notes + new.notes, baseline=base,
        )

    def _unaffected(self, updates: dict) -> list[str]:
        return [c.incident_id for c in self.open_controllers() if c.incident_id not in updates]

    # ------------------------------------------------------------------ close
    def close_incident(self, incident_id: str) -> OperationsUpdate:
        ctrl = self._require_open(incident_id)
        ctrl.close()
        updates: dict[str, PlanUpdate] = {}
        waiting = [c for c in self.open_controllers() if self._short(c)]
        for other in self._by_priority(waiting):
            self._record(updates, other, other.replan(ResourcesFreed()))
        return OperationsUpdate(
            "close", {"type": "incident_closed", "incident_id": incident_id},
            updates, [], self._unaffected(updates),
        )

    # ------------------------------------------------------------ reallocation
    def _resolve_shortfall(
        self, ctrl: ReplanningController, updates: dict, reallocs: list, depth: int = 0
    ) -> None:
        """If `ctrl` still lacks ambulances, take units from lower-priority incidents
        (within the policy), then replan the requester and every donor."""
        pol = self.policy
        d = ctrl.decision
        if not pol.enabled or depth >= MAX_CHAIN_DEPTH or d.unfilled_als + d.unfilled_bls == 0:
            return

        my_rank = SEV_INDEX[d.priority]
        protect = SEV_INDEX[pol.protect_priority]
        cap: dict[str, int] = {}
        donor_of: dict[str, str] = {}
        for other in self.open_controllers():
            if other is ctrl:
                continue
            rank = SEV_INDEX[other.decision.priority]
            if my_rank - rank < pol.min_priority_gap or rank >= protect:
                continue
            units = [u["ambulance_id"] for u in other.decision.dispatch_ambulances]
            allowed = len(units) - pol.keep_minimum_units
            if allowed <= 0:
                continue
            cap[other.incident_id] = allowed
            donor_of.update({u: other.incident_id for u in units})
        if not donor_of:
            return

        raw = self.resource_agent.search_ambulances(
            ctrl.incident_node, [], only_ids=set(donor_of),
            max_distance_m=max(ctrl.radii_km) * 1000.0,
        )
        pool = [to_ambulance_candidate(a) for a in raw]
        eta = {c.ambulance_id: c.eta_minutes for c in pool}
        kind = {c.ambulance_id: c.kind for c in pool}

        chosen: list[str] = []
        while pool:
            residual = replace(
                ctrl.state, ambulances=pool, als_required=d.unfilled_als,
                bls_required=d.unfilled_bls, committed_ambulance_ids=frozenset(),
            )
            chosen = list(solve_assignment(residual, self.cost_config).roles)
            counts = Counter(donor_of[u] for u in chosen)
            over = next((dn for dn, n in counts.items() if n > cap[dn]), None)
            if over is None:
                break
            drop = max((u for u in chosen if donor_of[u] == over), key=lambda u: eta[u])
            pool = [c for c in pool if c.ambulance_id != drop]
            chosen = []
        if not chosen:
            return

        by_donor: dict[str, list[str]] = {}
        for u in chosen:
            by_donor.setdefault(donor_of[u], []).append(u)

        self.ledger.transfer(chosen, ctrl.incident_id)
        for donor_id in sorted(by_donor):
            donor_prio = self.controllers[donor_id].decision.priority
            for u in sorted(by_donor[donor_id]):
                reallocs.append({
                    "ambulance_id": u, "type": kind[u],
                    "from_incident": donor_id, "to_incident": ctrl.incident_id,
                    "reason": (f"{ctrl.incident_id} ({d.priority}) had unfilled "
                               f"ambulance slots; {donor_id} has lower priority "
                               f"({donor_prio})."),
                })

        donors_text = ", ".join(sorted(by_donor))
        moved_text = ", ".join(sorted(chosen))
        req_update = ctrl.replan(AmbulanceReallocated(
            tuple(sorted(chosen)), donors_text, ctrl.incident_id))
        self._flag(req_update,
                   f"Reallocated {moved_text} from {donors_text} (lower priority).")
        self._record(updates, ctrl, req_update)

        donors = self._by_priority(self.controllers[i] for i in by_donor)
        for donor in donors:
            moved = tuple(sorted(by_donor[donor.incident_id]))
            du = donor.replan(AmbulanceReallocated(moved, donor.incident_id, ctrl.incident_id))
            self._flag(du, f"{', '.join(moved)} reallocated to {ctrl.incident_id} "
                           f"(higher priority {req_update.decision.priority}).")
            self._record(updates, donor, du)
            self._resolve_shortfall(donor, updates, reallocs, depth + 1)

    @staticmethod
    def _flag(update: PlanUpdate, reason: str) -> None:
        update.notes.append(reason)
        update.decision.needs_human_review = True
        update.decision.review_reasons.append(reason)
