"""Small builders shared by the coordinator tests."""

from src.rescue_ai.coordinator.adapter import model2_result_from_counts
from src.rescue_ai.coordinator.operations import OperationsCenter, PreemptionPolicy
from src.rescue_ai.resource_search_agent import ResourceSearchAgent


def amb(i, node, caps, status="available"):
    return {"ambulance_id": f"AMB-{i}", "location": node, "status": status,
            "capabilities": caps}


def hosp(i, node, caps, beds, status="open"):
    return {"hospital_id": f"HOSP-{i}", "name": f"Hospital {i}", "location": node,
            "status": status, "capabilities": caps, "available_beds": beds}


def center(ambulances, hospitals, **kwargs):
    agent = ResourceSearchAgent(ambulances=ambulances, hospitals=hospitals)
    return OperationsCenter(resource_agent=agent, **kwargs)


def units(decision):
    return sorted(d["ambulance_id"] for d in decision.dispatch_ambulances)


m2 = model2_result_from_counts


def worker_open_incidents(db_path, worker, count, barrier_file):
    """Run in a separate OS process: open incidents against a shared database."""
    import os
    import time
    from src.rescue_ai.coordinator.store import IncidentStore, PersistentOperations
    ops = PersistentOperations(IncidentStore(db_path))
    while not os.path.exists(barrier_file):          # start all workers together
        time.sleep(0.01)
    nodes = "ABCDEF"
    opened = []
    for i in range(count):
        severe = (worker + i) % 3
        update = ops.open_incident(
            model2_result_from_counts(severe, (worker * 2 + i) % 4 + 1),
            nodes[(worker + i) % 6], fire_reported=(i % 2 == 0))
        opened.append(next(iter(update.updates)))
    return opened
