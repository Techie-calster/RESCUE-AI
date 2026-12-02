"""
Report -> plan, in one call (no UI, no vision model needed).

    incident report (form fields + vision output, as saved in
    output/<name>/json/accident_detection.json)
        -> GPS to road-map node
        -> Model 2 (severity + resource demand)
        -> OperationsCenter (resource search, coordinator, ledger, persistence)

Used by the Streamlit app (integration.py). Can also be run directly on a saved
report:

    python -m src.rescue_ai.coordinator.pipeline output/crash2/json/accident_detection.json
    python -m src.rescue_ai.coordinator.pipeline report.json --fire --traffic 0.5 --db :memory:
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from .. import severity_resource_demand as model2
from .adapter import incident_node_from_report
from .operations import OperationsUpdate


@dataclass
class PipelineOutcome:
    incident_id: str
    node: str
    snap_distance_m: Optional[float]     # None when the node was chosen by hand
    model2_result: dict[str, Any]
    update: OperationsUpdate


def analyse_report(
    report: dict[str, Any],
    ops,
    *,
    fire_reported: bool = False,
    traffic_level: float = 0.0,
    node: Optional[str] = None,
    incident_id: Optional[str] = None,
) -> PipelineOutcome:
    """Run Model 2 and open the incident in `ops` (an OperationsCenter or
    PersistentOperations).

    Raises ValueError if the report's GPS position is outside the demo map and no
    `node` was given (the caller can then ask for an intersection), or if the
    node is unknown.
    """
    snap = None
    if node is None:
        node, snap = incident_node_from_report(report)
    model2_result = model2.analyze_accident(report)
    update = ops.open_incident(
        model2_result, node, incident_id=incident_id,
        fire_reported=fire_reported, traffic_level=traffic_level,
    )
    return PipelineOutcome(
        incident_id=next(iter(update.updates)), node=node, snap_distance_m=snap,
        model2_result=model2_result, update=update,
    )


def main(argv=None) -> None:
    from .store import IncidentStore, PersistentOperations, default_db_path

    p = argparse.ArgumentParser(description="Analyse a saved incident report.")
    p.add_argument("report", type=Path, help="accident_detection.json from the vision step")
    p.add_argument("--fire", action="store_true", help="fire/smoke reported at the scene")
    p.add_argument("--traffic", type=float, default=0.3, help="road congestion 0..1")
    p.add_argument("--node", help="map intersection to use instead of the report's GPS")
    p.add_argument("--db", default=None,
                   help="incident database file, or ':memory:' (default: shared database)")
    args = p.parse_args(argv)

    ops = PersistentOperations(IncidentStore(args.db or default_db_path()))
    outcome = analyse_report(
        json.loads(args.report.read_text()), ops, fire_reported=args.fire,
        traffic_level=args.traffic, node=args.node,
    )
    decision = outcome.update.updates[outcome.incident_id].decision
    print(f"Incident {outcome.incident_id} at node {outcome.node}")
    print(json.dumps(decision.to_dict(), indent=2))


if __name__ == "__main__":
    main()
