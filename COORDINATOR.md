# Coordinator Agent, Replanning and Multi-Incident Operations

The trained, non-LLM decision model at the centre of RESCUE-AI
(`src/rescue_ai/coordinator/`), plus event-driven replanning, multi-incident
resource sharing and persistence.

```
GPS ──nearest_node──> map node
Model 2 output ──┐
Resource Search ─┼─> IncidentState ─> CoordinatorAgent ─> CoordinatorDecision
(5→10→15 km)  ───┘                     │
                                       ├─ priority model       (learned)
                                       ├─ ambulance scorer     (learned)
                                       ├─ hospital scorer      (learned)  -> primary hospital
                                       ├─ patient allocation   (rules)    -> split across hospitals
                                       └─ safety guard + review flags (rules)

Event ─> OperationsCenter ─> replan only affected incidents (priority order)
              │                ├─ shared ResourceLedger (ambulances + beds)
              │                └─ priority-based reallocation (policy, flagged)
              └─ PersistentOperations ─> SQLite event log (replayed on startup)
```

## Run everything with one command

```bash
streamlit run integration.py
```

Form -> vision -> Model 2 -> resource search -> coordinator -> dispatcher view (plan, map, each
model's output, replanning controls, all incidents). The same flow without a browser, from a
saved vision report:

```bash
python -m src.rescue_ai.coordinator.pipeline output/crash2/json/accident_detection.json --fire --traffic 0.5
```

## Use it

```python
import json
from src.rescue_ai import severity_resource_demand as model2
from src.rescue_ai.resource_search_agent import ResourceSearchAgent
from src.rescue_ai.coordinator import CoordinatorAgent
from src.rescue_ai.coordinator.adapter import incident_node_from_report, state_from_pipeline

report = json.load(open("output/crash2/json/accident_detection.json"))
node, _ = incident_node_from_report(report)
state = state_from_pipeline(model2.analyze_accident(report), node, ResourceSearchAgent())
decision = CoordinatorAgent().decide(state)
```

Several incidents at once:

```python
from src.rescue_ai.coordinator.operations import OperationsCenter
from src.rescue_ai.coordinator.replanning import RoadBlocked

ops = OperationsCenter()                         # one shared world
ops.open_incident(model2_result_a, "E", incident_id="A")
update = ops.open_incident(model2_result_b, "C", incident_id="B")
update.reallocations                              # units moved between incidents, if any
ops.handle_event(RoadBlocked("B", "C"))           # replans only affected incidents
ops.close_incident("A")                           # frees units/beds, replans waiting incidents
```

Persistent (survives restarts, shareable between processes):

```python
from src.rescue_ai.coordinator.store import IncidentStore, PersistentOperations
ops = PersistentOperations(IncidentStore("data/rescue_ai.sqlite"))
```

## Commands

| Task | Command |
|---|---|
| Whole project in the browser | `streamlit run integration.py` |
| Saved report -> plan, no browser | `python -m src.rescue_ai.coordinator.pipeline <report.json>` |
| Demo (decisions, search radius, split, replanning, several incidents) | `python -m src.rescue_ai.coordinator.demo` |
| (Re)train + evaluate | `python -m src.rescue_ai.coordinator.train` |
| API server | `python -m uvicorn src.rescue_ai.api:app --reload` |
| Use another database file | set `RESCUE_AI_DB=/path/to/file.sqlite` |
| Tests | `python -m pytest tests -v` |

## How the coordinator is trained (PDF section 15)

1. `simulator.py` generates random emergency states whose severity / demand follow Model 2's rules.
2. `optimizer.py` solves each one: Hungarian assignment for ambulances, cost argmin for the hospital, rule-based priority escalation.
3. `model.py` trains RandomForest and gradient-boosting versions of three models on those labels; `train.py` picks the better one on validation data and reports once on a held-out test set.

## Learned vs. rules

| Learned | Rule-based (on purpose) |
|---|---|
| dispatch priority | hard feasibility (unavailable / closed / full -> never chosen) |
| which ambulances | priority never below Model 2's severity |
| primary hospital | CRITICAL -> trauma hospital whenever one is feasible |
| | splitting patients across hospitals |
| | reallocation between incidents |
| | response-action text, human-review flags |

If the model file is missing **or damaged**, the agent falls back to the optimizer and says so
(`decision_source = "optimizer_fallback"`, `needs_human_review = true`).

## Search radius (5 → 10 → 15 km)

The Resource Search Agent looks within 5 km of road distance; if the needed units or beds are not
there it widens to 10 km, then 15 km, and stops at the first radius that is enough.

* Ambulances are "enough" when the needed ALS count is present and total units cover all slots (ALS can cover a BLS slot).
* Hospitals are "enough" when free beds cover every patient and, if anyone is severe, a trauma hospital is among them.
* If even 15 km is not enough, the best-found set is returned with `sufficient = false`; the decision records this under `search` and in `review_reasons`. Nothing is faked.
* The synthetic map has two outlying places (G ≈ 7.5 km, H ≈ 14 km from E) so this can actually trigger.

## Splitting patients across hospitals

The learned model picks a primary hospital. `allocation.py` then places everyone:
severe patients first (primary, then the best-ranked others, favouring trauma beds), then non-severe
(primary first, then nearest, mildly avoiding trauma beds). Patients with no bed anywhere are
reported as `unplaced_patients`. A split is always flagged for human confirmation.

## Several incidents at once

* One shared world; a **ledger** records which incident holds which ambulances and beds. Others cannot see them.
* Equal priority: first come, first served.
* **Reallocation** (only to fill an unfilled ambulance slot, only from a *strictly lower*-priority incident). Defaults in `PreemptionPolicy`: incidents at HIGH or CRITICAL never donate; a donor always keeps at least one unit; BLS units cannot cover an ALS slot. Every move is returned under `reallocations`, noted on both incidents and flagged for human review. The donor replans and reports its own shortfall.
* Beds are **never** taken from another incident; patients are split instead.
* World events replan only the incidents they affect (e.g. a failed unit → only the incident holding it), highest priority first.
* Closing an incident releases its units and beds and replans waiting incidents.
* When one operation replans an incident several times, the response merges them: original trigger, and the net change (plan before vs after).

## Replanning rules (PDF section 16)

| Event | Components re-run |
|---|---|
| `ambulance_unavailable` / `ambulance_available` | ambulance search (ETAs) + coordinator |
| `road_blocked` / `road_cleared` | ambulance + hospital search (ETAs) + coordinator |
| `hospital_full` / `hospital_capacity_changed` | hospital search (ETAs) + coordinator |
| `casualties_increased` | Model 2 rules + both searches + coordinator |
| `fire_detected` | Model 2 rules + coordinator |
| *(internal)* `ambulance_reallocated`, `resources_freed` | searches + coordinator |

* The Route Agent runs inside the Resource Search Agent, so "re-run Route" means re-running the relevant search.
* More casualties also re-run the searches (the PDF table omits this): the number of units/beds needed, and so the search radius, changes.
* **Continuity:** ambulances already dispatched stay while available and reachable; only the gap is filled.
* Every update reports `static_plan_valid`, `cost_static_plan`, `cost_replanned` and `replan_time_ms` (Phase 8 evaluation).

## Persistence

An append-only SQLite log of operations (open / event / close) is replayed on startup. The system
is deterministic, so the same model + starting world + ordered events rebuild the same state.

* An operation is logged only if it succeeded, in the same transaction. After an unexpected error memory is rebuilt from the log.
* Several processes can share one file: each replays others' entries before writing; SQLite's write lock orders writers. Tested with three separate OS processes opening incidents at the same moment (unique ids, identical replayed state, nothing double-booked); heavier loads are untested.
* The model and the starting world are fingerprinted. If either changed since the log was written, a warning is recorded (`GET /agents/coordinator/operations` → `store.warnings`), because replayed plans may differ from what operators saw. The original plans stay in the `plans` audit table (`GET .../incidents/{id}/audit`).
* An entry that can no longer be replayed is skipped and reported, never fatal.

## Location mapping

`synthetic_map.NODE_COORDINATES` gives each intersection a **fictional** lat/lon (central Delhi, so the sample report falls inside the map). `nearest_node()` snaps a GPS point to the closest intersection and **raises** if it is more than 5 km from every one. Replace with real OSM data when you adopt it.

## Read this before trusting the numbers

* The labels come from `CostConfig` in `optimizer.py`. Metrics measure **agreement with that cost function**, not real-world dispatch quality. Have the weights reviewed by someone with EMS domain knowledge before claiming more than "the model imitates its optimizer".
* All training data is simulated; distributions are assumptions.
* **Split plans, reallocation and multi-incident behaviour are rules layered on top of the learned decision.** The model was trained on single incidents with a single hospital, and the primary hospital is still chosen against that single-hospital cost. Re-train against these cases before evaluating them as learned behaviour.
* **The reallocation policy is a prototype default, not an operational standard.** Taking an ambulance from one emergency for another is an ethical and legal decision; defaults are deliberately conservative and always flagged for a human. Have dispatch professionals set `PreemptionPolicy`.
* Reallocation is only ever applied to ambulances that are still in the plan; units are not tracked in motion, so ETAs are from their stored base location.
* SQLite and event-log replay suit a prototype or one site: replay time grows with the log (no snapshots) and it is not a multi-machine database. Changing the model or sample data makes old logs replay differently (you are warned).
* The learned ambulance/hospital scorers were trained on up to 16 ambulances and 7 hospitals; fleets far larger than that are untested.
* The Streamlit app's form -> vision step is your existing code and needs `ultralytics`/PyTorch and the vision weights in `models/`. It was **not run end to end** while building the app (those were unavailable in the build environment); everything after vision was run on the real saved vision output of `crash2`, and the app itself was tested headlessly and booted on a real Streamlit server.
* The form's "reported casualties" is shown next to what vision found (a mismatch is flagged), but it is not used to decide anything: a human confirms extra casualties through *More casualties found*.
* Research prototype; not for real dispatch.
