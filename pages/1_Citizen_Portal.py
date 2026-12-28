"""
Module B: Citizen Portal — Grievance Registration, ML Suggestions, & Tracking.
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from components.theme import apply_civic_theme, render_sidebar_auth_status  # noqa: E402
from src.database.connection import get_db_session  # noqa: E402
from src.database.models import User  # noqa: E402
from src.database.repository import (  # noqa: E402
    create_complaint,
    get_complaint_by_tracking_id,
    get_complaints_for_user,
)
from src.inference.predictor import BOROUGH_DEFAULT_COORDS, CivicPulsePredictor  # noqa: E402

st.set_page_config(page_title="Citizen Portal — CivicPulse AI", layout="wide")
apply_civic_theme()
render_sidebar_auth_status()


@st.cache_resource
def load_predictor() -> CivicPulsePredictor:
    return CivicPulsePredictor()


st.title("Citizen Grievance Portal")
auth_user = st.session_state.get("auth_user")
if not auth_user:
    st.warning("Please sign in or register on the **Home** page to access the Citizen Portal.")
    st.stop()

predictor = load_predictor()
if not predictor.is_ready():
    st.error("Trained model artifacts were not found in `models/`. See `RUN_AND_DEPLOY.md` for setup instructions.")
    st.stop()

tab_submit, tab_history, tab_track = st.tabs([
    "Register New Complaint",
    "My Complaint History",
    "Track by ID",
])

with tab_submit:
    st.subheader("Submit a Public Infrastructure Complaint")
    col1, col2 = st.columns([1.2, 1.0], gap="large")

    with col1:
        title = st.text_input("Complaint Title", placeholder="e.g., No heat in apartment building")
        description = st.text_area(
            "Complaint Description",
            height=120,
            placeholder="Describe the urban issue clearly (e.g., Broken streetlight on corner, pothole, loud music, water leak).",
        )
        c_b, c_l = st.columns(2)
        borough = c_b.selectbox(
            "Borough / Region",
            ["BROOKLYN", "QUEENS", "MANHATTAN", "BRONX", "STATEN ISLAND"],
        )
        location_type = c_l.selectbox(
            "Premise / Location Type",
            [
                "Street/Sidewalk",
                "Residential Building",
                "Commercial",
                "Park/Playground",
                "Highway",
                "Subway Station",
                "Unspecified",
            ],
        )
        street_address = st.text_input("Street Address (optional)", placeholder="e.g., 120 Flatbush Ave")

        if st.button("Analyze with CivicPulse AI", type="secondary"):
            if not title.strip() and not description.strip():
                st.warning("Enter a complaint title or description first.")
            else:
                with st.spinner("Running NLP & ML inference..."):
                    st.session_state["last_prediction"] = predictor.predict(
                        title=title,
                        description=description,
                        borough=borough,
                        location_type=location_type,
                    )

    with col2:
        st.markdown("#### AI Pre-Submission Analysis")
        pred = st.session_state.get("last_prediction")
        if pred:
            st.info(
                f"**Suggested Category:** `{pred['predicted_category']}` "
                + (
                    f"(Confidence: {pred['confidence']*100:.1f}%)"
                    if pred["confidence"] is not None
                    else ""
                )
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("Suggested Dept", pred["suggested_agency"])
            m2.metric("Est. Resolution", f"{pred['predicted_duration_hours']:.1f} hrs")
            m3.metric("Priority (Rule)", pred["priority"])
            st.caption(
                "Estimated resolution duration is a statistical ML prediction, not a guaranteed SLA. "
                f"Priority method: {pred['priority_method']}."
            )
            if pred["keywords"]:
                st.markdown(
                    "**Extracted NLP Keywords:** "
                    + ", ".join([f"`{kw}` ({score:.2f})" for kw, score in pred["keywords"]])
                )
            if pred["top_probabilities"]:
                prob_df = pd.DataFrame(pred["top_probabilities"], columns=["Category", "Probability"])
                st.dataframe(prob_df, hide_index=True, use_container_width=True)
        else:
            st.markdown(
                '<div class="civic-panel">Click <strong>Analyze with CivicPulse AI</strong> to '
                "preview ML category classification, keyword extraction, department routing, and "
                "resolution duration estimates before submitting.</div>",
                unsafe_allow_html=True,
            )

    st.divider()
    available_categories = sorted(list(predictor.cat_agency_map.keys())) if predictor.cat_agency_map else ["Other"]
    default_cat = pred["predicted_category"] if pred and pred["predicted_category"] in available_categories else available_categories[0]
    selected_cat = st.selectbox(
        "Confirm or Override Complaint Category",
        available_categories,
        index=available_categories.index(default_cat),
    )

    if st.button("Submit Complaint", type="primary"):
        if not title.strip() or len(description.strip()) < 5:
            st.error("Please provide both a title and a description (at least 5 characters).")
        else:
            try:
                pred_final = pred or predictor.predict(
                    title=title, description=description, borough=borough, location_type=location_type
                )
                lat, lon = BOROUGH_DEFAULT_COORDS.get(borough, (40.7128, -74.0060))
                kw_str = ", ".join([kw for kw, _ in pred_final.get("keywords", [])])

                with get_db_session() as session:
                    db_user = session.query(User).filter(User.id == auth_user["id"]).first()
                    comp = create_complaint(
                        session=session,
                        citizen=db_user,
                        title=title,
                        description=description,
                        borough=borough,
                        location_type=location_type,
                        street_address=street_address,
                        latitude=lat,
                        longitude=lon,
                        citizen_selected_category=selected_cat,
                        predicted_category=pred_final["predicted_category"],
                        prediction_confidence=pred_final["confidence"],
                        predicted_duration_hours=pred_final["predicted_duration_hours"],
                        suggested_priority=pred_final["priority"],
                        suggested_department_code=pred_final["suggested_agency"],
                        extracted_keywords=kw_str,
                    )
                    tracking_id = comp.tracking_id
                st.session_state.pop("last_prediction", None)
                st.success(f"Complaint registered successfully! Your Tracking ID is **{tracking_id}**.")
            except Exception as exc:
                st.error(f"Could not submit complaint: {exc}")

with tab_history:
    st.subheader("My Submitted Complaints")
    with get_db_session() as session:
        db_user = session.query(User).filter(User.id == auth_user["id"]).first()
        rows = get_complaints_for_user(session, db_user, limit=100)
        if not rows:
            st.info("You have not submitted any complaints yet.")
        else:
            if any(c.is_demo for c in rows):
                st.caption("Records marked **Sample / Demo** are seeded demonstration entries.")
            data = [
                {
                    "Tracking ID": c.tracking_id,
                    "Title": c.title,
                    "Category": c.citizen_selected_category or c.predicted_category,
                    "Borough": c.borough,
                    "Dept": c.department.code if c.department else "Unassigned",
                    "Priority": c.final_priority,
                    "Status": c.status,
                    "Est. Hours": c.predicted_duration_hours,
                    "Record Type": "Sample / Demo" if c.is_demo else "Live Submission",
                    "Submitted": c.created_at.strftime("%Y-%m-%d %H:%M"),
                }
                for c in rows
            ]
            st.dataframe(pd.DataFrame(data), hide_index=True, use_container_width=True)

with tab_track:
    st.subheader("Track Complaint Status & Timeline")
    tid_input = st.text_input("Enter Tracking ID (e.g., CP-XXXXXXXX)")
    if st.button("Lookup Tracking ID"):
        if not tid_input.strip():
            st.warning("Enter a tracking ID.")
        else:
            try:
                with get_db_session() as session:
                    db_user = session.query(User).filter(User.id == auth_user["id"]).first()
                    comp = get_complaint_by_tracking_id(session, db_user, tid_input)
                    if not comp:
                        st.warning("No complaint found with that Tracking ID.")
                    else:
                        st.markdown(f"**{comp.title}** (`{comp.tracking_id}`)")
                        st.write(f"Status: `{comp.status}` | Priority: `{comp.final_priority}` | Borough: `{comp.borough}`")
                        if comp.resolution_remarks:
                            st.info(f"Administrator Remarks: {comp.resolution_remarks}")
                        hist_rows = [
                            {
                                "Timestamp": h.changed_at.strftime("%Y-%m-%d %H:%M"),
                                "From": h.old_status or "-",
                                "To": h.new_status,
                                "Remarks": h.remarks or "",
                            }
                            for h in sorted(comp.status_history, key=lambda x: x.changed_at)
                        ]
                        st.dataframe(pd.DataFrame(hist_rows), hide_index=True, use_container_width=True)
            except PermissionError as pe:
                st.error(str(pe))
