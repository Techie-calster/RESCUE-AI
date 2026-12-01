import json
import sqlite3

import pytest
from helpers import amb, hosp, m2, units

from src.rescue_ai.coordinator import CoordinatorAgent
from src.rescue_ai.coordinator.operations import (
    IncidentClosed, IncidentExists, OperationsCenter, UnknownIncident,
)
from src.rescue_ai.coordinator.replanning import (
    AmbulanceUnavailable, CasualtiesIncreased, FireDetected, HospitalFull, RoadBlocked,
)
from src.rescue_ai.coordinator.store import (
    IncidentStore, PersistentOperations, world_fingerprint,
)
from src.rescue_ai.resource_search_agent import ResourceSearchAgent

FLEET = [amb(1, "C", ["ALS"]), amb(2, "B", ["ALS"]), amb(3, "D", ["BLS"]),
         amb(4, "A", ["BLS"]), amb(5, "F", ["ALS"])]
HOSPITALS = [hosp(1, "E", ["TRAUMA"], 6), hosp(2, "A", [], 8), hosp(3, "B", ["TRAUMA"], 5)]


def make_center(coordinator):
    return OperationsCenter(
        coordinator=coordinator,
        resource_agent=ResourceSearchAgent(ambulances=FLEET, hospitals=HOSPITALS))


def open_ops(path, **kw):
    return PersistentOperations(IncidentStore(path), make_center=make_center, **kw)


def plans(ops):
    return {i["incident_id"]: (i["status"], i["priority"], i["ambulances"],
                               i["hospital_allocation"], i["unfilled_als"],
                               i["unfilled_bls"], i["revision"])
            for i in ops.snapshot()["incidents"]}


@pytest.fixture
def db(tmp_path):
    return tmp_path / "ops.sqlite"


def busy_session(ops):
    ops.open_incident(m2(1, 2), "E", incident_id="A")
    ops.open_incident(m2(0, 3), "C", incident_id="B")
    ops.handle_event(RoadBlocked("B", "C"))
    ops.handle_event(CasualtiesIncreased(1, 1), "B")
    ops.handle_event(AmbulanceUnavailable(units(ops.get("A").decision)[0]))
    ops.handle_event(HospitalFull(ops.get("A").decision.hospital["hospital_id"]), "A")
    ops.handle_event(FireDetected(), "A")
    ops.close_incident("B")
    ops.open_incident(m2(2, 0), "F", incident_id="C")


# -------------------------------------------------------------- persistence
def test_state_survives_restart(db):
    first = open_ops(db)
    busy_session(first)
    before = plans(first)
    blocked = first.snapshot()["blocked_roads"]
    ledger = first.snapshot()["ledger"]

    second = open_ops(db)                       # brand-new "process"
    assert plans(second) == before
    assert second.snapshot()["blocked_roads"] == blocked
    assert second.snapshot()["ledger"] == ledger
    assert second.warnings == []
    # and it keeps working
    second.handle_event(FireDetected(), "C")
    assert second.get("C").decision.fire_unit_required


def test_closed_incidents_stay_closed_after_restart(db):
    first = open_ops(db)
    first.open_incident(m2(0, 1), "E", incident_id="X")
    first.close_incident("X")
    second = open_ops(db)
    assert second.get("X").closed
    with pytest.raises(IncidentClosed):
        second.handle_event(FireDetected(), "X")
    with pytest.raises(IncidentExists):
        second.open_incident(m2(0, 1), "E", incident_id="X")


def test_unknown_incident_is_typed(db):
    with pytest.raises(UnknownIncident):
        open_ops(db).get("NOPE")


# -------------------------------------------------------------- failed ops
def test_failed_operations_are_not_logged(db):
    ops = open_ops(db)
    ops.open_incident(m2(0, 1), "E", incident_id="A")
    n = ops.store.log_length()
    for bad in (lambda: ops.handle_event(AmbulanceUnavailable("AMB-999")),
                lambda: ops.handle_event(RoadBlocked("A", "E")),
                lambda: ops.handle_event(FireDetected(), "NOPE"),
                lambda: ops.open_incident(m2(0, 1), "Z", incident_id="Q"),
                lambda: ops.open_incident(m2(0, 1), "E", incident_id="A")):
        with pytest.raises(ValueError):
            bad()
    assert ops.store.log_length() == n
    assert plans(open_ops(db)) == plans(ops)


def test_non_json_input_is_rejected_before_logging(db):
    ops = open_ops(db)
    with pytest.raises(TypeError):
        ops.open_incident({"incident_severity": object()}, "E", incident_id="A")
    assert ops.store.log_length() == 0
    ops.open_incident(m2(0, 1), "E", incident_id="B")     # still healthy


def test_unexpected_error_rebuilds_memory_from_log(db, monkeypatch):
    ops = open_ops(db)
    ops.open_incident(m2(1, 1), "E", incident_id="A")
    good = plans(ops)

    def boom(*a, **k):
        raise RuntimeError("disk on fire")
    monkeypatch.setattr(ops.center, "handle_event", boom)
    with pytest.raises(RuntimeError):
        ops.handle_event(FireDetected(), "A")
    monkeypatch.undo()
    assert plans(ops) == good                              # memory rebuilt, consistent
    assert ops.store.log_length() == 1
    ops.handle_event(FireDetected(), "A")                  # and usable again
    assert ops.get("A").decision.fire_unit_required


def test_failure_after_logging_rolls_back_the_log(db, monkeypatch):
    ops = open_ops(db)
    ops.open_incident(m2(1, 1), "E", incident_id="A")
    original = ops.store.write_transaction

    class FailingCommit:
        def __init__(self, cm): self.cm = cm
        def __enter__(self): return self.cm.__enter__()
        def __exit__(self, *exc):
            self.cm.__exit__(*exc)
            raise sqlite3.OperationalError("commit failed")
    monkeypatch.setattr(ops.store, "write_transaction", lambda: FailingCommit(original()))
    with pytest.raises(sqlite3.OperationalError):
        ops.handle_event(FireDetected(), "A")
    monkeypatch.undo()
    # The commit really happened in this simulation, so memory was rebuilt FROM the log.
    assert plans(open_ops(db)) == plans(ops)


# --------------------------------------------------- several processes, one db
def test_two_processes_share_one_database(db):
    p1, p2 = open_ops(db), open_ops(db)
    p1.open_incident(m2(1, 1), "E", incident_id="A")
    # p2 has not synced yet but its next write must account for A's resources
    p2.open_incident(m2(1, 1), "C", incident_id="B")
    assert not set(units(p1.get("A").decision)) & set(units(p2.get("B").decision))
    assert set(p1.incident_ids()) == set(p2.incident_ids()) == {"A", "B"}
    assert plans(p1) == plans(p2)


def test_generated_incident_ids_are_unique_across_processes(db):
    p1, p2 = open_ops(db), open_ops(db)
    ids = []
    for i in range(3):
        for p in (p1, p2):
            u = p.open_incident(m2(0, 1), "E")
            ids.append(next(iter(u.updates)))
    assert len(set(ids)) == 6


def test_event_in_one_process_visible_in_other(db):
    p1, p2 = open_ops(db), open_ops(db)
    p1.open_incident(m2(1, 1), "E", incident_id="A")
    p2.handle_event(RoadBlocked("B", "D"))
    assert p1.snapshot()["blocked_roads"] == [("B", "D")]


# ---------------------------------------------------------------- audit trail
def test_audit_keeps_the_plans_operators_saw(db):
    ops = open_ops(db)
    ops.open_incident(m2(1, 2), "E", incident_id="A")
    ops.handle_event(FireDetected(), "A")
    rows = ops.audit("A")
    assert [r["revision"] for r in rows] == [0, 1]
    assert rows[1]["update"]["event"]["type"] == "fire_detected"
    assert "baseline" not in rows[1]["update"]
    assert rows[1]["update"]["decision"]["fire_unit_required"] is True


# ------------------------------------------------------------- fingerprints
def test_changed_world_is_warned_about(db):
    open_ops(db).open_incident(m2(0, 1), "E", incident_id="A")

    def other_world(coord):
        return OperationsCenter(
            coordinator=coord,
            resource_agent=ResourceSearchAgent(ambulances=FLEET[:-1], hospitals=HOSPITALS))
    ops = PersistentOperations(IncidentStore(db), make_center=other_world)
    assert any("starting world" in w for w in ops.warnings)
    assert ops.snapshot()["store"]["warnings"] == ops.warnings


def test_changed_model_is_warned_about(db):
    first = open_ops(db)
    first.open_incident(m2(0, 1), "E", incident_id="A")
    fallback = CoordinatorAgent(model_path=db.parent / "missing.joblib")
    ops = open_ops(db, coordinator=fallback)
    assert any("model" in w for w in ops.warnings)
    assert fallback.fingerprint() == "optimizer_fallback"


def test_same_model_and_world_give_no_warning(db):
    open_ops(db).open_incident(m2(0, 1), "E", incident_id="A")
    assert open_ops(db).warnings == []


def test_fresh_database_never_warns(db):
    assert open_ops(db).warnings == []


def test_unreplayable_entry_is_skipped_and_reported(db):
    ops = open_ops(db)
    ops.open_incident(m2(0, 1), "E", incident_id="A")
    con = sqlite3.connect(db)
    con.execute("INSERT INTO log (ts, kind, incident_id, payload) VALUES (?,?,?,?)",
                ("now", "event", None, json.dumps(
                    {"event": {"type": "ambulance_unavailable", "ambulance_id": "AMB-404"},
                     "incident_id": None})))
    con.execute("INSERT INTO log (ts, kind, incident_id, payload) VALUES (?,?,?,?)",
                ("now", "mystery", None, "{}"))
    con.commit(); con.close()

    restored = open_ops(db)
    assert len(restored.warnings) == 2
    assert any("AMB-404" in w for w in restored.warnings)
    assert "A" in restored.incident_ids()                  # everything else intact
    restored.open_incident(m2(0, 1), "C", incident_id="B")  # still writable


def test_world_fingerprint_is_stable_and_sensitive():
    a = ResourceSearchAgent(ambulances=FLEET, hospitals=HOSPITALS)
    b = ResourceSearchAgent(ambulances=FLEET, hospitals=HOSPITALS)
    assert world_fingerprint(a) == world_fingerprint(b)
    a.route_agent.block_road("B", "C")
    assert world_fingerprint(a) != world_fingerprint(b)


def test_model_fingerprint_changes_when_file_changes(tmp_path):
    from src.rescue_ai.coordinator import CoordinatorModel
    from src.rescue_ai.coordinator.agent import DEFAULT_MODEL_PATH
    model = CoordinatorModel.load(DEFAULT_MODEL_PATH)
    copy = tmp_path / "m.joblib"
    model.save(copy)
    fp1 = CoordinatorAgent(model_path=copy).fingerprint()
    assert fp1 == CoordinatorAgent(model_path=copy).fingerprint()
    model.meta["trained_at"] = "retrained"
    model.save(copy)
    fp2 = CoordinatorAgent(model_path=copy).fingerprint()
    assert fp2 != fp1 and fp2.startswith("file:")


def test_corrupt_model_file_falls_back_instead_of_crashing(tmp_path):
    bad = tmp_path / "broken.joblib"
    bad.write_bytes(b"this is not a model")
    agent = CoordinatorAgent(model_path=bad)
    assert agent.model is None and agent.fingerprint() == "optimizer_fallback"
    from src.rescue_ai.coordinator import AmbulanceCandidate, HospitalCandidate, IncidentState
    d = agent.decide(IncidentState(
        severity="LOW", severe_patients=0, non_severe_patients=1, als_required=0,
        bls_required=1, ambulances=[AmbulanceCandidate("A", "BLS", 3)],
        hospitals=[HospitalCandidate("H", "H", 4, False, 3)]))
    assert d.decision_source == "optimizer_fallback" and d.needs_human_review


# ------------------------------------------------------------ in-memory mode
def test_in_memory_store_works():
    ops = PersistentOperations(IncidentStore(":memory:"), make_center=make_center)
    ops.open_incident(m2(1, 1), "E", incident_id="A")
    assert plans(ops)["A"][0] == "open"


# ----------------------------------------------- real OS processes, one database
def test_concurrent_processes_never_double_book(db):
    import multiprocessing as mp
    from helpers import worker_open_incidents
    from test_operations import check_invariants

    barrier = db.parent / "go"
    workers, per_worker = 3, 4
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        jobs = [pool.apply_async(worker_open_incidents, (str(db), w, per_worker, str(barrier)))
                for w in range(workers)]
        barrier.write_text("go")
        opened = [i for job in jobs for i in job.get(timeout=120)]

    assert len(opened) == len(set(opened)) == workers * per_worker   # unique ids everywhere
    fresh = PersistentOperations(IncidentStore(db))
    assert fresh.warnings == []
    assert len(fresh.incident_ids()) == workers * per_worker
    check_invariants(fresh.center)                                    # nothing double-booked
    assert fresh.store.log_length() == workers * per_worker
