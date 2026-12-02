"""
RESCUE-AI - Integration Controller (whole project, one command)

    form.py                  incident reporting form
      -> vision.py           accident / person / wound detection
      -> Model 2             severity + resource demand
      -> Resource Search     ambulances and hospitals (5 -> 10 -> 15 km)
      -> Coordinator Agent   response plan (trained model + safety rules)
      -> Replanning          simulate changes and watch the plan adapt
    dispatch_view.py         shows all of it

Run:
    streamlit run integration.py

Incidents are stored in a SQLite file (default data/rescue_ai.sqlite, or the file
named by the RESCUE_AI_DB environment variable), shared with the API server.
"""

import json
import tempfile
from pathlib import Path

import streamlit as st

import dispatch_view
import form
from src.rescue_ai.coordinator.pipeline import analyse_report
from src.rescue_ai.coordinator.store import (
    IncidentStore, PersistentOperations, default_db_path,
)

# NOTE: `vision` (YOLO / torch) is imported lazily, only when a report is
# analysed, so the page opens instantly and the dispatcher view works even on a
# machine without the vision stack installed.


# ============================================================
# SHARED RESOURCES
# ============================================================

@st.cache_resource
def load_vision_models():
    import vision
    return vision.load_models()


@st.cache_resource
def get_operations(db_path: str) -> PersistentOperations:
    """One shared OperationsCenter (ambulances, hospitals, roads, all incidents)."""
    return PersistentOperations(IncidentStore(db_path))


# ============================================================
# PROCESS INCIDENT  (vision step - unchanged behaviour)
# ============================================================

def process_incident(incident_data, image_bytes):
    import vision

    filename = Path(incident_data["image_filename"]).name

    with tempfile.TemporaryDirectory(prefix="rescue_ai_") as temp_dir:

        image_path = Path(temp_dir) / filename
        image_path.write_bytes(image_bytes)

        # Run Vision Agent
        models = load_vision_models()
        vision_result = vision.rescue_pipeline(image_path, models)

        # Merge incident details with vision output
        combined_result = {**incident_data, **vision_result}

        # Save complete report
        output_dir = Path(vision.OUTPUT_DIR) / image_path.stem / "json"
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / "accident_detection.json"
        with open(json_path, "w", encoding="utf-8") as file:
            json.dump(combined_result, file, indent=4, ensure_ascii=False)

        annotated = (Path(vision.OUTPUT_DIR) / image_path.stem / "annotated"
                     / f"{image_path.stem}_annotated.jpg")
        return combined_result, json_path, annotated


# ============================================================
# SESSION HELPERS
# ============================================================

_KEEP_ON_RESET = ("op_fire", "op_traffic")


def start_new_report():
    """Button callback: back to an empty form (operator settings are kept)."""
    ss = st.session_state
    keep = {k: ss[k] for k in _KEEP_ON_RESET if k in ss}
    ss.clear()
    ss.update(keep)


def _remember(incident_id, report, annotated):
    st.session_state.setdefault("reports", {})[incident_id] = {
        "report": report, "annotated": str(annotated) if annotated else None,
    }


def finish_analysis(ops, report, annotated, node=None):
    """Model 2 -> resource search -> coordinator. Sets session state on success;
    if the GPS position is outside the demo map, asks for an intersection."""
    ss = st.session_state
    try:
        outcome = analyse_report(
            report, ops, node=node,
            fire_reported=bool(ss.get("op_fire", False)),
            traffic_level=float(ss.get("op_traffic", 0.3)),
        )
    except ValueError as exc:
        ss["pending_report"] = {"report": report, "annotated": str(annotated)}
        ss["need_node_msg"] = str(exc)
        return False
    _remember(outcome.incident_id, report, annotated)
    ss["incident_id"] = outcome.incident_id
    ss.pop("pending_report", None)
    ss.pop("need_node_msg", None)
    return True


def _use_chosen_node(ops):
    ss = st.session_state
    pending = ss["pending_report"]
    finish_analysis(ops, pending["report"], pending["annotated"], node=ss["chosen_node"])


def clear_demo_data(ops):
    ops.reset()
    keep = {k: st.session_state[k] for k in _KEEP_ON_RESET if k in st.session_state}
    st.session_state.clear()
    st.session_state.update(keep)


# ============================================================
# SIDEBAR
# ============================================================

def render_sidebar(ops):
    with st.sidebar:
        st.header("Operator inputs")
        st.caption("Not part of the public form. Applied when a new report is analysed.")
        st.checkbox("Fire / smoke at the scene", key="op_fire")
        st.slider("Road congestion", 0.0, 1.0, 0.3, 0.05, key="op_traffic",
                  help="0 = clear roads, 1 = gridlock. Makes the coordinator weigh "
                       "hospital travel time more heavily.")
        st.divider()
        st.header("Demo data")
        n_open = len(ops.incident_ids("open"))
        st.caption(f"{n_open} open incident(s) in {ops.store.path}")
        confirm = st.checkbox("I want to delete all incidents", key="confirm_clear")
        st.button("Clear demo data", disabled=not confirm, on_click=clear_demo_data,
                  args=(ops,), key="clear_demo")


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

def main():
    st.set_page_config(page_title="RESCUE-AI", page_icon="🚑")
    ss = st.session_state
    ops = get_operations(default_db_path())
    render_sidebar(ops)

    # 1. An incident has been analysed: show the dispatcher view.
    if ss.get("incident_id"):
        dispatch_view.render_dispatch_view(ops, ss["incident_id"], start_new_report)
        return

    # 2. Vision failed.
    if ss.get("pipeline_failed"):
        st.error("Report submitted, but emergency analysis failed.")
        st.caption(ss.get("pipeline_error", "Unknown error"))
        st.button("Try again with a new report", on_click=start_new_report, key="retry_report")
        return

    # 3. Vision done, but the location is outside the demo map.
    if ss.get("pending_report"):
        st.warning(ss.get("need_node_msg", "The location is outside the demo map."))
        nodes = ops.center.resource_agent.route_agent.road_map.nodes(data=True)
        names = {n: d["name"] for n, d in nodes}
        st.selectbox("Place the incident at this intersection of the demo map:",
                     list(names), key="chosen_node",
                     format_func=lambda n: f"{n} - {names[n]}")
        st.button("Continue", on_click=_use_chosen_node, args=(ops,), type="primary",
                  key="continue_node")
        st.button("Cancel", on_click=start_new_report, key="cancel_node")
        return

    # 4. Show the form.
    incident_data, image_bytes = form.render_form()
    if incident_data is None or image_bytes is None:
        return

    # 5. Vision -> Model 2 -> coordinator.
    try:
        with st.spinner("RESCUE-AI is analysing the accident..."):
            report, _json_path, annotated = process_incident(incident_data, image_bytes)
        finish_analysis(ops, report, annotated)
        st.rerun()
    except Exception as error:
        ss["pipeline_failed"] = True
        ss["pipeline_error"] = f"{type(error).__name__}: {error}"
        st.rerun()


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":
    main()
