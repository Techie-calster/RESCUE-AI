"""
End-to-end demo:  incident JSON -> GPS to map node -> Model 2 -> Resource Search
                  -> Coordinator -> event-driven replanning

    python -m src.rescue_ai.coordinator.demo
    python -m src.rescue_ai.coordinator.demo path/to/accident_detection.json
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from .. import severity_resource_demand as model2
from ..resource_search_agent import ResourceSearchAgent
from .adapter import incident_node_from_report, model2_result_from_counts, state_from_pipeline
from .agent import CoordinatorAgent
from .operations import OperationsCenter
from .replanning import (
    AmbulanceUnavailable, CasualtiesIncreased, HospitalFull, ReplanningController,
    RoadBlocked, event_to_dict,
)

REPO = Path(__file__).resolve().parents[3]


def _severe_variant(report: dict) -> dict:
    """Make the sample report look like a 3-person crash with 2 severe wounds."""
    r = copy.deepcopy(report)
    r["person_detection"]["people"] = [{"person_id": i, "confidence": 0.9} for i in (1, 2, 3)]
    r["person_detection"]["count"] = 3
    r["wound_detection"]["people_total"] = 3
    r["wound_detection"]["people"] = [
        {"person_id": 1, "evaluation_status": "completed", "wound_detected": True,
         "wounds": [{"confidence": 0.91}]},
        {"person_id": 2, "evaluation_status": "completed", "wound_detected": True,
         "wounds": [{"confidence": 0.86}]},
        {"person_id": 3, "evaluation_status": "completed", "wound_detected": True,
         "wounds": [{"confidence": 0.55}]},
    ]
    return r


def _brief(update) -> None:
    d = update.decision
    units = ", ".join(f"{x['ambulance_id']}({x['type']},{x['eta_minutes']:g}m)"
                      for x in d.dispatch_ambulances)
    hospital = d.hospital["hospital_id"] if d.hospital else "NONE"
    print(f"  plan: priority={d.priority}  units=[{units}]  hospital={hospital}")
    print(f"  changes: {'; '.join(update.changes)}")
    if update.static_plan_valid is not None:
        print(f"  keeping the old plan would be {'OK' if update.static_plan_valid else 'INVALID'}"
              f" (cost {update.cost_static_plan} vs replanned {update.cost_replanned}); "
              f"replanned in {update.replan_time_ms} ms")
    if d.needs_human_review:
        print(f"  needs human review: {'; '.join(d.review_reasons)}")


def single_decisions(report: dict) -> None:
    node, dist = incident_node_from_report(report)
    print(f"Incident GPS maps to node {node} ({dist:.0f} m away)")
    for label, rep, fire, traffic in [
        ("Sample report (as submitted)", report, False, 0.2),
        ("Same scene, 3 injured (2 severe) + fire", _severe_variant(report), True, 0.6),
    ]:
        result = model2.analyze_accident(rep)
        state = state_from_pipeline(result, node, ResourceSearchAgent(),
                                    fire_reported=fire, traffic_level=traffic,
                                    incident_id=label)
        decision = CoordinatorAgent().decide(state)
        print(f"\n===== {label} =====")
        print(f"Model 2: severity={result['incident_severity']}  "
              f"ALS={result['resource_demand']['ALS_ambulances']}  "
              f"BLS={result['resource_demand']['BLS_ambulances']}")
        print(json.dumps(decision.to_dict(), indent=2))


def replanning_story(report: dict) -> None:
    """A fleet with spare units so replacements exist (the built-in sample data
    only has two ALS ambulances)."""
    def amb(i, node, caps):
        return {"ambulance_id": f"AMB-{i}", "location": node, "status": "available",
                "capabilities": caps}

    def hosp(i, node, caps, beds):
        return {"hospital_id": f"HOSP-{i}", "name": f"Hospital {i}", "location": node,
                "status": "open", "capabilities": caps, "available_beds": beds}

    agent = ResourceSearchAgent(
        ambulances=[amb(1, "B", ["ALS"]), amb(2, "A", ["ALS"]), amb(3, "D", ["ALS"]),
                    amb(4, "C", ["BLS"]), amb(5, "F", ["BLS"])],
        hospitals=[hosp(1, "B", ["TRAUMA"], 8), hosp(2, "D", [], 8),
                   hosp(3, "A", ["TRAUMA"], 8)],
    )
    node, _ = incident_node_from_report(report)
    result = model2.analyze_accident(_severe_variant(report))
    controller = ReplanningController(CoordinatorAgent(), agent)

    print("\n\n===== Replanning story =====")
    update = controller.start(result, node, traffic_level=0.3)
    print("\n[initial plan]")
    _brief(update)

    first_unit = update.decision.dispatch_ambulances[0]["ambulance_id"]
    hospital = update.decision.hospital["hospital_id"]
    for event in (
        AmbulanceUnavailable(first_unit),
        RoadBlocked("B", "C"),
        HospitalFull(hospital),
        CasualtiesIncreased(additional_severe=0, additional_non_severe=3),
    ):
        update = controller.handle(event)
        print(f"\n[event] {event_to_dict(event)}")
        print(f"  re-ran: {', '.join(update.components_rerun)}")
        _brief(update)


def _units(decision) -> str:
    return ", ".join(f"{u['ambulance_id']}({u['type']})" for u in decision.dispatch_ambulances) or "none"


def _beds(decision) -> str:
    return ", ".join(f"{e['hospital_id']} x{e['patients']}" for e in decision.hospital_allocation) or "none"


def search_and_split_story() -> None:
    """Search radius widening and patients split across hospitals."""
    print("\n\n===== Wider search + split patients =====")
    agent = ResourceSearchAgent()
    result = model2_result_from_counts(3, 4)            # 3 severe + 4 non-severe -> CRITICAL
    state = state_from_pipeline(result, "E", agent)
    decision = CoordinatorAgent().decide(state)
    print(f"Needs 3 ALS + 2 BLS; ambulance search reached {decision.search['ambulance_radius_km']:g} km")
    print(f"  units: {_units(decision)}")
    print(f"  7 patients placed: {_beds(decision)}  (unplaced: {decision.unplaced_patients})")
    for line in decision.response_actions:
        print("   -", line)


def multi_incident_story() -> None:
    """Three incidents sharing the same ambulances and hospitals."""
    print("\n\n===== Several incidents at once =====")
    ops = OperationsCenter()

    def show(update, ids):
        for i in ids:
            if i in update.updates:
                d = ops.get(i).decision
                print(f"  {i}: {d.priority:8s} units=[{_units(d)}] beds=[{_beds(d)}] "
                      f"unfilled ALS/BLS={d.unfilled_als}/{d.unfilled_bls}")

    print("\n[M1 opens: 5 non-severe]")
    show(ops.open_incident(model2_result_from_counts(0, 5), "E", incident_id="M1"), ["M1"])
    print("[M2 opens: 5 non-severe - BLS units are gone, so ALS units cover it]")
    show(ops.open_incident(model2_result_from_counts(0, 5), "E", incident_id="M2"), ["M2"])
    print("[BIG opens: 4 severe patients, CRITICAL, needs 4 ALS]")
    update = ops.open_incident(model2_result_from_counts(4, 0), "E", incident_id="BIG")
    show(update, ["BIG", "M2"])
    for move in update.reallocations:
        print(f"  -> {move['ambulance_id']} moved {move['from_incident']} -> {move['to_incident']}")
    for note in update.updates["M2"].notes:
        print(f"  note (M2): {note}")
    print("[BIG closes: its units and beds are released, waiting incidents replan]")
    update = ops.close_incident("BIG")
    show(update, ["M2", "M1"])


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("report", nargs="?",
                   default=str(REPO / "output/crash2/json/accident_detection.json"))
    args = p.parse_args(argv)
    report = json.loads(Path(args.report).read_text())
    single_decisions(report)
    search_and_split_story()
    replanning_story(report)
    multi_incident_story()


if __name__ == "__main__":
    main()
