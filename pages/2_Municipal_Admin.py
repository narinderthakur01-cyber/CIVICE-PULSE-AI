"""
Module C: Municipal Administration Console (ADMIN role required).
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from components.theme import apply_civic_theme, render_sidebar_auth_status  # noqa: E402
from src.database.connection import get_db_session  # noqa: E402
from src.database.models import Department, User  # noqa: E402
from src.database.repository import (  # noqa: E402
    VALID_PRIORITIES,
    VALID_STATUSES,
    admin_update_complaint,
    get_complaints_for_user,
)

st.set_page_config(page_title="Municipal Admin — CivicPulse AI", layout="wide")
apply_civic_theme()
render_sidebar_auth_status()

st.title("Municipal Administration Console")
auth_user = st.session_state.get("auth_user")
if not auth_user:
    st.warning("Please sign in as an Administrator on the **Home** page.")
    st.stop()
if auth_user["role"] != "ADMIN":
    st.error("Access Denied: This console is restricted to Municipal Administrators (`ADMIN` role).")
    st.stop()

with get_db_session() as session:
    admin_obj = session.query(User).filter(User.id == auth_user["id"]).first()
    all_complaints = get_complaints_for_user(session, admin_obj, limit=500)
    departments = [d.code for d in session.query(Department).order_by(Department.code).all()]

    records = [
        {
            "id": c.id,
            "Tracking ID": c.tracking_id,
            "Citizen": c.citizen.full_name if c.citizen else "Unknown",
            "Title": c.title,
            "Description": c.description,
            "Category": c.citizen_selected_category or c.predicted_category or "Other",
            "Predicted Category": c.predicted_category,
            "Confidence": c.prediction_confidence,
            "Est. Hours": c.predicted_duration_hours,
            "Borough": c.borough,
            "Department": c.department.code if c.department else "NYPD",
            "Suggested Priority": c.suggested_priority,
            "Priority": c.final_priority,
            "Status": c.status,
            "Remarks": c.resolution_remarks or "",
            "Record Type": "Sample / Demo" if c.is_demo else "Live Submission",
            "Created": c.created_at,
        }
        for c in all_complaints
    ]

df = pd.DataFrame(records)

# Top KPI Row (computed live from PostgreSQL complaints)
total_c = len(df)
pending_c = int((df["Status"] == "PENDING").sum()) if total_c else 0
in_prog_c = int(df["Status"].isin(["ASSIGNED", "IN_PROGRESS"]).sum()) if total_c else 0
resolved_c = int((df["Status"] == "RESOLVED").sum()) if total_c else 0
res_rate = round(resolved_c / total_c * 100, 1) if total_c else 0.0
med_est = round(float(df["Est. Hours"].median()), 1) if total_c and df["Est. Hours"].notna().any() else 0.0

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Registered", total_c)
k2.metric("Pending", pending_c)
k3.metric("Assigned / In Progress", in_prog_c)
k4.metric("Resolved", f"{resolved_c} ({res_rate}%)")
k5.metric("Median Est. Duration", f"{med_est}h")

if df.empty:
    st.info("No newly registered citizen complaints in PostgreSQL yet.")
    st.stop()

# Filters & Export
st.subheader("Complaint Triage & Filtering")
f1, f2, f3 = st.columns(3)
status_f = f1.selectbox("Filter by Status", ["ALL", *VALID_STATUSES])
borough_f = f2.selectbox("Filter by Borough", ["ALL"] + sorted(df["Borough"].unique().tolist()))
search_f = f3.text_input("Search Tracking ID / Title / Description")

filtered = df.copy()
if status_f != "ALL":
    filtered = filtered[filtered["Status"] == status_f]
if borough_f != "ALL":
    filtered = filtered[filtered["Borough"] == borough_f]
if search_f.strip():
    q = search_f.strip().lower()
    filtered = filtered[
        filtered["Tracking ID"].str.lower().str.contains(q)
        | filtered["Title"].str.lower().str.contains(q)
        | filtered["Description"].str.lower().str.contains(q)
    ]

display_cols = [
    "Tracking ID", "Title", "Category", "Borough", "Department",
    "Priority", "Status", "Est. Hours", "Record Type", "Created"
]
if (filtered["Record Type"] == "Sample / Demo").any():
    st.caption("Records marked **Sample / Demo** are seeded demonstration entries.")
st.dataframe(filtered[display_cols], hide_index=True, use_container_width=True)

csv_bytes = filtered[display_cols].to_csv(index=False).encode("utf-8")
st.download_button("Export Filtered Records (CSV)", data=csv_bytes, file_name="civicpulse_admin_complaints.csv", mime="text/csv")

st.divider()
col_manage, col_charts = st.columns([1.0, 1.1], gap="large")

with col_manage:
    st.subheader("Manage Selected Complaint")
    if filtered.empty:
        st.info("No complaints match the current filter.")
    else:
        selected_tid = st.selectbox("Select Tracking ID", filtered["Tracking ID"].tolist())
        row = filtered[filtered["Tracking ID"] == selected_tid].iloc[0]

        st.markdown(f"**{row['Title']}** — Submitted by `{row['Citizen']}`")
        st.caption(row["Description"])
        st.write(
            f"ML Predicted Category: `{row['Predicted Category']}` "
            f"| Rule-Suggested Priority: `{row['Suggested Priority']}`"
        )

        if "admin_update_msg" in st.session_state:
            st.success(st.session_state.pop("admin_update_msg"))

        with st.form("admin_update_form"):
            new_status = st.selectbox("Update Status", VALID_STATUSES, index=list(VALID_STATUSES).index(row["Status"]))
            new_priority = st.selectbox("Priority (Override)", VALID_PRIORITIES, index=list(VALID_PRIORITIES).index(row["Priority"]))
            dept_idx = departments.index(row["Department"]) if row["Department"] in departments else 0
            new_dept = st.selectbox("Assign Department", departments, index=dept_idx)
            remarks = st.text_area("Resolution / Triage Remarks", value=row["Remarks"])
            save_btn = st.form_submit_button("Save Update", type="primary")
            if save_btn:
                with get_db_session() as session:
                    adm = session.query(User).filter(User.id == auth_user["id"]).first()
                    admin_update_complaint(
                        session=session,
                        admin_user=adm,
                        complaint_id=int(row["id"]),
                        new_status=new_status,
                        new_priority=new_priority,
                        department_code=new_dept,
                        remarks=remarks,
                    )
                st.session_state["admin_update_msg"] = f"Updated {selected_tid} to `{new_status}`."
                st.rerun()

with col_charts:
    st.subheader("Live Operations Breakdown")
    c_cat = px.bar(
        df["Category"].value_counts().reset_index(),
        x="count", y="Category", orientation="h",
        title="Registered Complaints by Category",
        labels={"count": "Complaints"},
        color_discrete_sequence=["#0F766E"],
    )
    c_cat.update_xaxes(dtick=1)
    c_cat.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(c_cat, use_container_width=True)

    c_pri = px.pie(
        df["Priority"].value_counts().reset_index(),
        names="Priority", values="count",
        title="Priority Distribution",
        color_discrete_sequence=["#DC2626", "#D97706", "#0F766E"],
    )
    c_pri.update_layout(height=260, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(c_pri, use_container_width=True)
