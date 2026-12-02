"""
RESCUE-AI - dispatcher view.

Everything an operator sees after a report has been analysed:

    Response plan   ambulances, hospitals (patients may be split), actions, review flags
    Map             incident, dispatched units and hospitals, routes, blocked roads
    Model outputs   what vision, Model 2 and the coordinator each produced
    Replanning      simulate changes (unit breaks down, road blocked, ...) and see the new plan
    All incidents   every open incident, who holds which ambulances/beds

Used by integration.py. All state lives in the shared incident store; the only
Streamlit session state kept here is UI plumbing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import folium
import streamlit as st
from streamlit_folium import st_folium

from src.rescue_ai.coordinator.replanning import (
    AmbulanceAvailable, AmbulanceUnavailable, CasualtiesIncreased, FireDetected,
    HospitalCapacityChanged, HospitalFull, RoadBlocked, RoadCleared,
)
from src.rescue_ai.synthetic_map import NODE_COORDINATES

PRIORITY_ICON = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🟠", "CRITICAL": "🔴"}

EVENT_CHOICES = [
    "Ambulance breaks down",
    "Ambulance returns to service",
    "Road blocked",
    "Road reopened",
    "Hospital full",
    "Hospital capacity changed",
    "More casualties found",
    "Fire detected",
]


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------
def _ambulance_location(agent, ambulance_id: str) -> Optional[str]:
    for a in agent.ambulances:
        if a["ambulance_id"] == ambulance_id:
            return a["location"]
    return None


def _hospital_location(agent, hospital_id: str) -> Optional[str]:
    for h in agent.hospitals:
        if h["hospital_id"] == hospital_id:
            return h["location"]
    return None


def _path_coords(agent, start: str, end: str) -> Optional[list]:
    if start == end:
        return None
    try:
        nodes = agent.route_agent.calculate_route(start, end)["route"]
    except ValueError:
        return None
    return [NODE_COORDINATES[n] for n in nodes]


def _incident_latlon(ctrl, report: Optional[dict]) -> tuple[float, float]:
    loc = (report or {}).get("location") or {}
    if isinstance(loc.get("latitude"), (int, float)) and isinstance(loc.get("longitude"), (int, float)):
        return float(loc["latitude"]), float(loc["longitude"])
    return NODE_COORDINATES[ctrl.incident_node]


# ----------------------------------------------------------------------------
# map
# ----------------------------------------------------------------------------
def build_map(ctrl, report: Optional[dict]) -> folium.Map:
    agent = ctrl.resource_agent
    decision = ctrl.decision
    lat, lon = _incident_latlon(ctrl, report)
    fmap = folium.Map(location=[lat, lon], zoom_start=13)

    # Road network (grey), blocked roads (red dashed).
    for u, v in agent.route_agent.road_map.edges():
        folium.PolyLine([NODE_COORDINATES[u], NODE_COORDINATES[v]],
                        color="#9aa0a6", weight=2, opacity=0.6).add_to(fmap)
    for u, v in agent.route_agent.blocked_roads:
        folium.PolyLine([NODE_COORDINATES[u], NODE_COORDINATES[v]], color="red",
                        weight=4, dash_array="8", tooltip=f"Blocked: {u}-{v}").add_to(fmap)
    for node, (nlat, nlon) in NODE_COORDINATES.items():
        folium.CircleMarker([nlat, nlon], radius=3, color="#5f6368", fill=True,
                            tooltip=f"Intersection {node}").add_to(fmap)

    # Incident and where it was snapped onto the road network.
    node_lat, node_lon = NODE_COORDINATES[ctrl.incident_node]
    folium.Marker([lat, lon], tooltip=f"Incident {ctrl.incident_id}",
                  icon=folium.Icon(color="red", icon="exclamation-sign")).add_to(fmap)
    if (lat, lon) != (node_lat, node_lon):
        folium.PolyLine([[lat, lon], [node_lat, node_lon]], color="red", weight=2,
                        dash_array="3", tooltip=f"Snapped to intersection {ctrl.incident_node}"
                        ).add_to(fmap)

    # Dispatched ambulances.
    for unit in decision.dispatch_ambulances:
        loc = _ambulance_location(agent, unit["ambulance_id"])
        if loc is None:
            continue
        coords = _path_coords(agent, loc, ctrl.incident_node)
        if coords:
            folium.PolyLine(coords, color="#1a73e8", weight=5, opacity=0.8,
                            tooltip=f"{unit['ambulance_id']} -> incident").add_to(fmap)
        folium.Marker(NODE_COORDINATES[loc], icon=folium.Icon(color="blue", icon="plus-sign"),
                      tooltip=f"{unit['ambulance_id']} ({unit['type']}) ETA {unit['eta_minutes']:g} min"
                      ).add_to(fmap)

    # Receiving hospitals.
    for entry in decision.hospital_allocation:
        loc = _hospital_location(agent, entry["hospital_id"])
        if loc is None:
            continue
        coords = _path_coords(agent, ctrl.incident_node, loc)
        if coords:
            folium.PolyLine(coords, color="#188038", weight=5, opacity=0.8,
                            tooltip=f"Incident -> {entry['name']}").add_to(fmap)
        folium.Marker(NODE_COORDINATES[loc], icon=folium.Icon(color="green", icon="home"),
                      tooltip=f"{entry['name']}: {entry['patients']} patient(s)"
                              f"{' (trauma)' if entry['trauma_capable'] else ''}").add_to(fmap)
    return fmap


# ----------------------------------------------------------------------------
# tabs
# ----------------------------------------------------------------------------
def _plan_tab(ctrl) -> None:
    d = ctrl.decision
    st.subheader("Ambulances")
    if d.dispatch_ambulances:
        st.dataframe(
            [{"Ambulance": u["ambulance_id"], "Type": u["type"],
              "ETA (min)": u["eta_minutes"], "Fills slot": u["slot_filled"],
              "Already en route": "yes" if u["already_dispatched"] else "",
              "Model score": u["selection_score"]} for u in d.dispatch_ambulances],
            hide_index=True)
    else:
        st.write("No ambulance could be assigned.")
    if d.unfilled_als or d.unfilled_bls:
        st.error(f"Could not find {d.unfilled_als} ALS and {d.unfilled_bls} BLS unit(s).")

    st.subheader("Hospitals")
    if d.hospital_allocation:
        st.dataframe(
            [{"Hospital": e["name"], "Trauma": "yes" if e["trauma_capable"] else "no",
              "Patients": e["patients"],
              "Severe / non-severe": f"{e['severe']} / {e['non_severe']}",
              "ETA (min)": e["eta_minutes"], "Beds free": e["available_beds"]}
             for e in d.hospital_allocation], hide_index=True)
        if len(d.hospital_allocation) > 1:
            st.info("No single hospital has enough free beds, so patients are split.")
    else:
        st.write("No hospital assigned.")
    if d.unplaced_patients:
        st.error(f"{d.unplaced_patients} patient(s) have no bed in any open hospital.")

    st.subheader("Actions")
    for action in d.response_actions:
        st.markdown(f"- {action}")

    s = d.search
    st.caption(
        f"Search radius used: ambulances {s.get('ambulance_radius_km')} km, "
        f"hospitals {s.get('hospital_radius_km')} km"
        + (" (widened because nearer resources were not enough)."
           if s.get("ambulance_radius_expanded") or s.get("hospital_radius_expanded") else "."))
    with st.expander("Technical details (full decision as JSON)"):
        st.json(d.to_dict())


def _models_tab(ctrl, details: Optional[dict]) -> None:
    report = (details or {}).get("report")
    m2 = ctrl.model2_result
    d = ctrl.decision

    st.subheader("1. Vision models")
    if report:
        annotated = (details or {}).get("annotated")
        if annotated and Path(annotated).exists():
            st.image(str(annotated), caption="Annotated accident image")
        acc = report.get("accident_detection", {})
        ppl = report.get("person_detection", {})
        wnd = report.get("wound_detection", {})
        c = st.columns(4)
        c[0].metric("Accident detected", "yes" if acc.get("detected") else "no",
                    f"conf {acc.get('confidence')}" if acc.get("confidence") is not None else None,
                    delta_color="off")
        c[1].metric("People detected", ppl.get("count", "-"))
        c[2].metric("Visibly injured", wnd.get("visually_injured_people", "-"))
        c[3].metric("Wounds found", wnd.get("total_wounds_detected", "-"))
        with st.expander("Raw vision output"):
            st.json({k: report.get(k) for k in
                     ("accident_detection", "person_detection", "wound_detection")})
    else:
        st.caption("Vision details are only kept for incidents reported in this browser session.")

    st.subheader("2. Severity and resource demand (Model 2)")
    c = st.columns(3)
    c[0].metric("Severity", m2.get("incident_severity", "-"))
    demand = m2.get("resource_demand", {})
    c[1].metric("Ambulances needed (ALS / BLS)",
                f"{demand.get('ALS_ambulances', 0)} / {demand.get('BLS_ambulances', 0)}")
    c[2].metric("Paramedic teams", demand.get("paramedic_teams", 0))
    if m2.get("incident_severity_uncertain"):
        st.warning("This assessment is provisional: some people could not be fully evaluated.")
    for reason in m2.get("severity_reasons", []):
        st.markdown(f"- {reason}")
    for warning in m2.get("warnings", []):
        st.caption(f"⚠ {warning}")
    stats = m2.get("patient_statistics", {})
    if report is not None and "reported_casualties" in report:
        reported, known = report["reported_casualties"], stats.get("total_injured", 0)
        if reported > known:
            st.warning(
                f"The reporter said {reported} casualt{'y' if reported == 1 else 'ies'}, "
                f"but the system currently counts {known} injured. Vision only sees visible "
                "injuries. If more are confirmed, use *More casualties found* in the "
                "Replanning tab.")
    with st.expander("Patient statistics"):
        st.json(stats)

    st.subheader("3. Coordinator")
    c = st.columns(3)
    c[0].metric("Decision source", d.decision_source.replace("_", " "))
    c[1].metric("Model confidence", f"{d.confidence:.2f}")
    c[2].metric("Safety overrides", len(d.safety_overrides))
    for o in d.safety_overrides:
        st.markdown(f"- {o}")


def _map_tab(ctrl, details: Optional[dict]) -> None:
    st.caption("Blue: ambulances and routes to the incident. Green: receiving hospitals. "
               "Red dashed: blocked roads. Positions are intersections of the demo map.")
    st_folium(build_map(ctrl, (details or {}).get("report")), height=460,
              returned_objects=[], key=f"map_{ctrl.incident_id}_{ctrl.history[-1].revision}")


# ---- replanning ------------------------------------------------------------
def _build_event(ss):
    label = ss["evt_type"]
    if label == "Ambulance breaks down":
        return AmbulanceUnavailable(ss["evt_amb"])
    if label == "Ambulance returns to service":
        return AmbulanceAvailable(ss["evt_amb"])
    if label == "Road blocked":
        a, b = ss["evt_road"].split("-")
        return RoadBlocked(a, b)
    if label == "Road reopened":
        a, b = ss["evt_road"].split("-")
        return RoadCleared(a, b)
    if label == "Hospital full":
        return HospitalFull(ss["evt_hosp"])
    if label == "Hospital capacity changed":
        return HospitalCapacityChanged(ss["evt_hosp"], int(ss["evt_beds"]))
    if label == "More casualties found":
        return CasualtiesIncreased(int(ss["evt_severe"]), int(ss["evt_nonsevere"]))
    return FireDetected()


def _apply_event(ops, incident_id: str) -> None:
    ss = st.session_state
    try:
        update = ops.handle_event(_build_event(ss), incident_id)
        ss["last_update"] = (incident_id, update)
        ss["event_error"] = None
    except ValueError as exc:
        ss["event_error"] = str(exc)


def _close_incident(ops, incident_id: str) -> None:
    try:
        ss = st.session_state
        ss["last_update"] = (incident_id, ops.close_incident(incident_id))
        ss["event_error"] = None
    except ValueError as exc:
        st.session_state["event_error"] = str(exc)


def _render_update(update, incident_id: str) -> None:
    ev = update.event or {}
    st.subheader("Latest change")
    st.caption(f"Event: {ev.get('type', '-')}")
    mine = update.updates.get(incident_id)
    if mine is None:
        st.success("This change did not affect the plan for this incident.")
    else:
        st.markdown("**What changed in this incident's plan**")
        for line in mine.changes:
            st.markdown(f"- {line}")
        for note in mine.notes:
            st.warning(note)
        c = st.columns(3)
        c[0].metric("Re-ran", len(mine.components_rerun))
        c[1].metric("Replan time", f"{mine.replan_time_ms:g} ms")
        if mine.static_plan_valid is not None:
            c[2].metric("Old plan still valid?", "yes" if mine.static_plan_valid else "NO")
            if not mine.static_plan_valid:
                for issue in mine.static_plan_issues:
                    st.markdown(f"- ⚠ {issue}")
        st.caption("Components re-run: " + ", ".join(mine.components_rerun))
    if update.reallocations:
        st.markdown("**Ambulances moved between incidents** (confirm with a dispatcher)")
        for r in update.reallocations:
            st.markdown(f"- {r['ambulance_id']} ({r['type']}): {r['from_incident']} → "
                        f"{r['to_incident']}. {r['reason']}")
    others = [i for i in update.updates if i != incident_id]
    if others:
        st.info("Also replanned: " + ", ".join(others))


def _replan_tab(ops, ctrl) -> None:
    iid = ctrl.incident_id
    if ctrl.closed:
        st.info("This incident is closed.")
        return
    agent = ctrl.resource_agent
    planned = {u["ambulance_id"] for u in ctrl.decision.dispatch_ambulances}
    st.caption("Simulate something changing and watch the plan adapt. Only the "
               "parts of the system the change affects are re-run.")
    label = st.selectbox("What happened?", EVENT_CHOICES, key="evt_type")

    if label in ("Ambulance breaks down", "Ambulance returns to service"):
        ids = [a["ambulance_id"] for a in agent.ambulances]
        kinds = {a["ambulance_id"]: "ALS" if "ALS" in a["capabilities"] else "BLS"
                 for a in agent.ambulances}
        st.selectbox("Ambulance", ids, key="evt_amb", format_func=lambda i: (
            f"{i} ({kinds[i]})" + ("  ← assigned to this incident" if i in planned else "")))
    elif label == "Road blocked":
        roads = [f"{u}-{v}" for u, v in agent.route_agent.road_map.edges()]
        st.selectbox("Road", roads, key="evt_road")
    elif label == "Road reopened":
        blocked = [f"{u}-{v}" for u, v in agent.route_agent.blocked_roads]
        if blocked:
            st.selectbox("Road", blocked, key="evt_road")
        else:
            st.caption("No road is currently blocked.")
    elif label in ("Hospital full", "Hospital capacity changed"):
        used = {e["hospital_id"] for e in ctrl.decision.hospital_allocation}
        names = {h["hospital_id"]: h["name"] for h in agent.hospitals}
        st.selectbox("Hospital", list(names), key="evt_hosp", format_func=lambda i: (
            f"{names[i]}" + ("  ← receiving patients" if i in used else "")))
        if label == "Hospital capacity changed":
            st.number_input("Free beds now", min_value=0, max_value=100, value=2, key="evt_beds")
    elif label == "More casualties found":
        st.number_input("Additional severe patients", min_value=0, max_value=20, value=1,
                        key="evt_severe")
        st.number_input("Additional non-severe patients", min_value=0, max_value=20, value=0,
                        key="evt_nonsevere")

    disabled = label == "Road reopened" and not agent.route_agent.blocked_roads
    st.button("Apply change", on_click=_apply_event, args=(ops, iid), disabled=disabled,
              type="primary", key="evt_apply")
    if st.session_state.get("event_error"):
        st.error(st.session_state["event_error"])

    last = st.session_state.get("last_update")
    if last and last[0] == iid:
        _render_update(last[1], iid)

    st.divider()
    st.button("Close this incident (release its ambulances and beds)",
              on_click=_close_incident, args=(ops, iid), key="close_incident")
    if len(ctrl.history) > 1:
        with st.expander("Plan history"):
            for u in ctrl.history:
                what = (u.event or {}).get("type", "initial plan")
                st.markdown(f"**Revision {u.revision}** - {what}")
                for line in u.changes:
                    st.markdown(f"- {line}")


def _all_tab(ops) -> None:
    snap = ops.snapshot()
    rows = [{"Incident": i["incident_id"], "Status": i["status"],
             "Priority": f"{PRIORITY_ICON.get(i['priority'], '')} {i['priority']}",
             "Node": i["node"], "Ambulances": ", ".join(i["ambulances"]),
             "Hospitals": ", ".join(f"{e['hospital_id']} x{e['patients']}"
                                    for e in i["hospital_allocation"]),
             "Missing ALS/BLS": f"{i['unfilled_als']}/{i['unfilled_bls']}",
             "No bed": i["unplaced_patients"]} for i in snap["incidents"]]
    st.dataframe(rows, hide_index=True)
    st.caption(f"Blocked roads: {', '.join('-'.join(r) for r in snap['blocked_roads']) or 'none'}")
    store = snap["store"]
    for w in store["warnings"]:
        st.warning(w)
    st.caption(f"Stored in {store['path']} ({store['log_entries']} log entries). "
               "The API server shows the same incidents.")


# ----------------------------------------------------------------------------
# entry point
# ----------------------------------------------------------------------------
def _choose_incident() -> None:
    st.session_state["incident_id"] = st.session_state["incident_picker"]


def render_dispatch_view(ops, incident_id: str, on_new_report) -> None:
    """Show the dispatcher view for `incident_id`.

    `on_new_report` is called (as a button callback) to go back to the form.
    """
    try:
        ctrl = ops.get(incident_id)
    except ValueError:
        st.error(f"Incident {incident_id!r} no longer exists (the demo data may have been cleared).")
        st.button("Report a new incident", on_click=on_new_report, key="new_report_missing")
        return

    details = st.session_state.get("reports", {}).get(incident_id)
    d = ctrl.decision

    ids = ops.incident_ids()
    top = st.columns([3, 1])
    top[0].selectbox(
        "Incident", ids, index=ids.index(incident_id), key="incident_picker",
        on_change=_choose_incident,
        format_func=lambda i: f"{i}  ·  {ops.get(i).decision.priority}"
                              + ("  ·  closed" if ops.get(i).closed else ""))
    top[1].write("")
    top[1].button("Report another", on_click=on_new_report, key="new_report")

    st.header(f"{PRIORITY_ICON[d.priority]} Incident {incident_id}")
    if ctrl.closed:
        st.info("This incident is closed; its ambulances and beds were released.")
    if d.decision_source != "learned":
        st.error("The trained coordinator model could not be loaded. This plan comes from "
                 "the optimizer fallback.")
    if d.needs_human_review and not ctrl.closed:
        st.warning("**A dispatcher should review this plan:**\n\n"
                   + "\n".join(f"- {r}" for r in d.review_reasons))

    placed = sum(e["patients"] for e in d.hospital_allocation)
    need = max(1, ctrl.state.injured)
    c = st.columns(4)
    c[0].metric("Priority", d.priority)
    c[1].metric("Severity (Model 2)", ctrl.state.severity
                + (" (provisional)" if ctrl.state.severity_uncertain else ""))
    c[2].metric("First ambulance", f"{d.estimated_first_arrival_min:g} min"
                if d.estimated_first_arrival_min is not None else "-")
    c[3].metric("Patients with a bed", f"{placed} / {need}")

    tabs = st.tabs(["Response plan", "Map", "Model outputs", "Replanning", "All incidents"])
    with tabs[0]:
        _plan_tab(ctrl)
    with tabs[1]:
        _map_tab(ctrl, details)
    with tabs[2]:
        _models_tab(ctrl, details)
    with tabs[3]:
        _replan_tab(ops, ctrl)
    with tabs[4]:
        _all_tab(ops)
