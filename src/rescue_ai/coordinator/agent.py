"""
RESCUE-AI Coordinator Agent.

    IncidentState --> [trained priority / ambulance / hospital models]
                  --> [decoding + safety guard]
                  --> CoordinatorDecision

What is learned vs. what is rule-based
--------------------------------------
LEARNED (from optimizer decisions on simulated scenarios):
    * dispatch priority
    * which ambulances to send
    * which hospital to use
RULE-BASED (deliberately, not learned):
    * hard feasibility filters (unavailable ambulance / closed or full hospital
      can never be chosen)
    * safety guard: priority is never lower than the upstream severity; a
      CRITICAL incident goes to a trauma hospital whenever one is feasible
    * response-action text (derived from the decision)
    * human-review flags

If no trained model file is found the agent falls back to the optimizer so the
pipeline still works; the decision records `decision_source` so this is never
silent.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Optional

from .allocation import allocate_patients
from .model import CoordinatorModel
from .optimizer import CostConfig, DEFAULT_COSTS, solve, solve_assignment
from .schemas import (
    SEV_INDEX, SEVERITY_LEVELS,
    CoordinatorDecision, IncidentState,
)

log = logging.getLogger(__name__)

# <repo>/models/coordinator.joblib   (this file: <repo>/src/rescue_ai/coordinator/agent.py)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[3] / "models" / "coordinator.joblib"

LOW_CONFIDENCE = 0.55


class CoordinatorAgent:
    def __init__(
        self,
        model: Optional[CoordinatorModel] = None,
        model_path: Optional[str | Path] = None,
        cost_config: CostConfig = DEFAULT_COSTS,
        low_confidence: float = LOW_CONFIDENCE,
    ):
        self.cost_config = cost_config
        self.low_confidence = low_confidence
        self.model = model
        self._model_file: Optional[Path] = None
        if self.model is None:
            path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
            try:
                self.model = CoordinatorModel.load(path)
                self._model_file = path
            except Exception as exc:       # missing, corrupt, wrong format, ...
                # A damaged model file must not take the whole service down.
                # Every decision is then marked "optimizer_fallback" and flagged
                # for human review, so this is never silent.
                log.error(
                    "Coordinator model unavailable (%s: %s); using optimizer fallback.",
                    type(exc).__name__, exc,
                )

    # ------------------------------------------------------------------- public
    def fingerprint(self) -> str:
        """Short id of the decision logic in use. Stored with persisted incidents
        so a restart can warn if the model changed (replayed plans may differ)."""
        if self.model is None:
            return "optimizer_fallback"
        if self._model_file is not None:
            return "file:" + hashlib.sha256(self._model_file.read_bytes()).hexdigest()[:16]
        meta = {k: self.model.meta.get(k) for k in
                ("family", "seed", "n_incidents", "trained_at", "sklearn_version")}
        return "meta:" + hashlib.sha256(
            json.dumps(meta, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def decide(self, state: IncidentState) -> CoordinatorDecision:
        state.validate()
        if self.model is None:
            return self._decide_fallback(state)
        return self._decide_learned(state)

    # ------------------------------------------------------------------ learned
    def _decide_learned(self, state: IncidentState) -> CoordinatorDecision:
        overrides: list[str] = []

        # 1. Priority (never below the upstream severity).
        priority, priority_conf = self.model.predict_priority(state)
        if SEV_INDEX[priority] < SEV_INDEX[state.severity]:
            overrides.append(
                f"Priority raised from {priority} to {state.severity} "
                "(never below upstream severity)."
            )
            priority = state.severity

        # 2. Ambulances. Units already dispatched (replanning) are kept; the model
        #    only fills the remaining gap. Otherwise: fill ALS slots with the
        #    best-scoring ALS units, then the remaining slots with the
        #    best-scoring units of any kind.
        committed, residual = self._split_committed(state)
        amb_scores: dict[str, float] = {}
        amb_ids = list(committed)
        if residual is not None:
            amb_scores = self.model.score_ambulances(residual)
            amb_ids += self._select_ambulances(residual, amb_scores)

        # 3. Hospital: best-scoring feasible hospital, subject to the safety rule.
        hosp_scores = self.model.score_hospitals(state)
        hospital_id = self._select_hospital(state, hosp_scores, priority, overrides)
        total = sum(hosp_scores.values())
        hosp_conf = (hosp_scores[hospital_id] / total) if (hospital_id and total > 0) else 0.0

        chosen_amb_scores = [amb_scores.get(i, 1.0) for i in amb_ids] or [0.0]
        confidence = min(
            priority_conf,
            sum(chosen_amb_scores) / len(chosen_amb_scores),
            hosp_conf if hospital_id else 1.0,
        )
        return self._assemble(
            state, priority, amb_ids, amb_scores, hospital_id,
            confidence, "learned", overrides,
        )

    @staticmethod
    def _split_committed(state: IncidentState):
        """Separate already-dispatched units from the gap still to be filled.

        Returns (committed_ids, residual_state). `residual_state` is the problem
        left after crediting the committed units (an ALS unit may cover a BLS
        slot), or None when the committed units already cover all demand.
        With no committed units the residual is the original state.
        """
        available = {a.ambulance_id: a for a in state.available_ambulances()}
        committed = [i for i in sorted(state.committed_ambulance_ids) if i in available]
        if not committed:
            return [], state

        als_req, bls_req = state.effective_demand()
        c_als = sum(available[i].kind == "ALS" for i in committed)
        c_bls = len(committed) - c_als
        als_left = max(0, als_req - c_als)
        bls_left = max(0, bls_req - c_bls - max(0, c_als - als_req))
        if als_left + bls_left == 0:
            return committed, None
        residual = replace(
            state,
            ambulances=[a for a in state.ambulances if a.ambulance_id not in committed],
            als_required=als_left,
            bls_required=bls_left,
            committed_ambulance_ids=frozenset(),
        )
        return committed, residual

    def _select_ambulances(
        self, state: IncidentState, scores: dict[str, float]
    ) -> list[str]:
        als_req, bls_req = state.effective_demand()
        eta = {a.ambulance_id: a.eta_minutes for a in state.available_ambulances()}
        kind = {a.ambulance_id: a.kind for a in state.available_ambulances()}

        def ranked(ids):
            return sorted(ids, key=lambda i: (-scores.get(i, 0.0), eta[i], i))

        chosen = ranked([i for i in eta if kind[i] == "ALS"])[:als_req]
        remaining = [i for i in eta if i not in chosen]
        chosen += ranked(remaining)[:bls_req]
        return chosen

    def _select_hospital(
        self,
        state: IncidentState,
        scores: dict[str, float],
        priority: str,
        overrides: list[str],
    ) -> Optional[str]:
        feasible = {h.hospital_id: h for h in state.feasible_hospitals()}
        if not feasible:
            return None

        def ranked(ids):
            return sorted(
                ids, key=lambda i: (-scores.get(i, 0.0), feasible[i].eta_minutes, i)
            )

        choice = ranked(feasible)[0]
        if priority == "CRITICAL" and not feasible[choice].trauma:
            trauma_ids = [i for i, h in feasible.items() if h.trauma]
            if trauma_ids:
                new = ranked(trauma_ids)[0]
                overrides.append(
                    f"CRITICAL incident: hospital changed from {choice} to trauma "
                    f"centre {new}."
                )
                choice = new
        return choice

    # ----------------------------------------------------------------- fallback
    def _decide_fallback(self, state: IncidentState) -> CoordinatorDecision:
        plan = solve(state, self.cost_config)
        priority = plan.priority
        if SEV_INDEX[priority] < SEV_INDEX[state.severity]:
            priority = state.severity
        committed, residual = self._split_committed(state)
        if committed:
            amb_ids = list(committed)
            if residual is not None:
                amb_ids += list(solve_assignment(residual, self.cost_config).roles)
        else:
            amb_ids = list(plan.ambulance_roles)
        return self._assemble(
            state, priority, amb_ids, {}, plan.hospital_id,
            1.0, "optimizer_fallback", [],
        )

    # ----------------------------------------------------------------- assembly
    def _assemble(
        self,
        state: IncidentState,
        priority: str,
        amb_ids: list[str],
        amb_scores: dict[str, float],
        hospital_id: Optional[str],
        confidence: float,
        source: str,
        overrides: list[str],
    ) -> CoordinatorDecision:
        assignment = solve_assignment(state, self.cost_config, restrict_to=amb_ids)
        by_id = {a.ambulance_id: a for a in state.available_ambulances()}
        dispatch = sorted(
            (
                {
                    "ambulance_id": i,
                    "type": by_id[i].kind,
                    "eta_minutes": by_id[i].eta_minutes,
                    "slot_filled": assignment.roles.get(i, by_id[i].kind),
                    "selection_score": round(amb_scores[i], 3) if i in amb_scores else None,
                    "already_dispatched": i in state.committed_ambulance_ids,
                }
                for i in amb_ids
            ),
            key=lambda d: (d["eta_minutes"], d["ambulance_id"]),
        )

        hospital = None
        if hospital_id is not None:
            h = next(x for x in state.feasible_hospitals() if x.hospital_id == hospital_id)
            hospital = {
                "hospital_id": h.hospital_id, "name": h.name,
                "eta_minutes": h.eta_minutes, "trauma_capable": h.trauma,
                "available_beds": h.available_beds,
            }

        allocation, unplaced = allocate_patients(state, hospital_id, self.cost_config)

        unfilled_als, unfilled_bls = assignment.unfilled_als, assignment.unfilled_bls
        review = self._review_reasons(
            state, priority, hospital, allocation, unplaced,
            unfilled_als, unfilled_bls, confidence, source, overrides,
        )
        actions = self._actions(
            state, priority, dispatch, hospital, allocation, unplaced,
            unfilled_als, unfilled_bls,
        )
        return CoordinatorDecision(
            incident_id=state.incident_id,
            priority=priority,
            dispatch_ambulances=dispatch,
            hospital=hospital,
            unfilled_als=unfilled_als,
            unfilled_bls=unfilled_bls,
            paramedic_teams=state.paramedic_teams,
            police_required=state.police_required,
            fire_unit_required=state.fire_reported,
            response_actions=actions,
            estimated_first_arrival_min=(
                dispatch[0]["eta_minutes"] if dispatch else None
            ),
            confidence=round(confidence, 3),
            needs_human_review=bool(review),
            review_reasons=review,
            safety_overrides=overrides,
            decision_source=source,
            hospital_allocation=allocation,
            unplaced_patients=unplaced,
            search={
                "ambulance_radius_km": state.ambulance_search_radius_km,
                "hospital_radius_km": state.hospital_search_radius_km,
                "ambulance_radius_expanded": state.ambulance_search_expanded,
                "hospital_radius_expanded": state.hospital_search_expanded,
                "ambulances_sufficient": state.ambulance_search_sufficient,
                "hospitals_sufficient": state.hospital_search_sufficient,
            },
        )

    def _review_reasons(
        self, state, priority, hospital, allocation, unplaced,
        unfilled_als, unfilled_bls, confidence, source, overrides,
    ) -> list[str]:
        reasons = []
        if state.severity_uncertain:
            reasons.append("Upstream severity assessment is incomplete/provisional.")
        if unfilled_als or unfilled_bls:
            reasons.append(
                f"Resource shortfall: {unfilled_als} ALS and {unfilled_bls} BLS "
                "slot(s) could not be filled - request additional units."
            )
        if not state.ambulance_search_sufficient:
            reasons.append(
                f"Too few ambulances found even within "
                f"{state.ambulance_search_radius_km:g} km."
            )
        if hospital is None:
            reasons.append("No open hospital with free beds is available.")
        else:
            if SEV_INDEX[priority] >= SEV_INDEX["HIGH"] and not hospital["trauma_capable"]:
                reasons.append("HIGH/CRITICAL incident but no trauma-capable hospital is feasible.")
            if len(allocation) > 1:
                parts = ", ".join(f"{e['hospital_id']} x{e['patients']}" for e in allocation)
                reasons.append(
                    f"Patients are split across {len(allocation)} hospitals ({parts}) "
                    "because no single hospital has enough free beds."
                )
            severe_off_trauma = [
                e["hospital_id"] for e in allocation
                if e["severe"] and not e["trauma_capable"]
            ]
            if severe_off_trauma and SEV_INDEX[priority] >= SEV_INDEX["HIGH"]:
                reasons.append(
                    "Severe patient(s) placed at non-trauma hospital "
                    f"{', '.join(severe_off_trauma)}: trauma beds are full."
                )
        if unplaced:
            reasons.append(
                f"{unplaced} patient(s) have no available bed in any open hospital."
            )
        if not state.hospital_search_sufficient and hospital is not None:
            reasons.append(
                f"Hospital capacity looks insufficient even within "
                f"{state.hospital_search_radius_km:g} km."
            )
        if state.injured >= 10:
            reasons.append("Mass-casualty-scale incident: confirm the plan with a supervisor.")
        if overrides:
            reasons.append("Safety guard overrode the learned model.")
        if source != "learned":
            reasons.append("Trained model not loaded; optimizer fallback was used.")
        elif confidence < self.low_confidence:
            reasons.append(f"Low model confidence ({confidence:.2f}).")
        return reasons

    def _actions(
        self, state, priority, dispatch, hospital, allocation, unplaced,
        unfilled_als, unfilled_bls,
    ) -> list[str]:
        actions = []
        if dispatch:
            units = ", ".join(f"{d['ambulance_id']} ({d['type']})" for d in dispatch)
            actions.append(f"Dispatch {units} at {priority} priority.")
        if state.ambulance_search_expanded and state.ambulance_search_radius_km:
            actions.append(
                f"Ambulance search widened to {state.ambulance_search_radius_km:g} km "
                "(nearer units were insufficient)."
            )
        if state.paramedic_teams:
            actions.append(f"Send {state.paramedic_teams} paramedic team(s) to the scene.")
        if state.police_required:
            actions.append("Dispatch police to the scene.")
        if state.fire_reported:
            actions.append("Dispatch fire unit (fire/smoke reported).")
        if allocation:
            for entry in allocation:
                if entry["trauma_capable"] and (
                    entry["severe"] or SEV_INDEX[priority] >= SEV_INDEX["HIGH"]
                ):
                    actions.append(f"Notify trauma centre: {entry['name']}.")
                who = (f"{entry['severe']} severe + {entry['non_severe']} non-severe"
                       if len(allocation) > 1 else f"{entry['patients']} patient(s)")
                actions.append(
                    f"Reserve {entry['patients']} emergency bed(s) at {entry['name']} ({who})."
                )
            if len(allocation) > 1:
                actions.append("Confirm patient split with receiving hospitals.")
        elif hospital is None:
            actions.append("Escalate to dispatcher: no hospital currently available.")
        if unplaced:
            actions.append(
                f"Find beds for {unplaced} more patient(s) (wider area / mutual aid)."
            )
        if unfilled_als or unfilled_bls:
            actions.append("Request additional ambulances (mutual aid / wider search radius).")
        if state.injured >= 10:
            actions.append("Flag for mass-casualty protocol review.")
        return actions
