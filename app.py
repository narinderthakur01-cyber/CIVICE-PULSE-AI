"""
CivicPulse AI — Main Entrypoint & Module A: Public Landing Page + Auth Portal.
"""

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from components.theme import apply_civic_theme, render_sidebar_auth_status  # noqa: E402
from src.authentication.auth import authenticate_user, register_citizen  # noqa: E402
from src.database.connection import get_db_session  # noqa: E402

st.set_page_config(
    page_title="CivicPulse AI — Public Grievance Management & Urban Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_civic_theme()
render_sidebar_auth_status()

st.markdown(
    """
    <div class="civic-banner">
        <h1>CivicPulse AI</h1>
        <p class="civic-subtitle">Public Grievance Management and Urban Analytics</p>
        <p>
            Submit complaints, review AI-assisted category and routing suggestions,
            track case status, and explore historical NYC 311 data.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

act_col1, act_col2, _ = st.columns([1, 1, 1.2])
with act_col1:
    st.page_link(
        "pages/1_Citizen_Portal.py",
        label="Submit or Track a Complaint",
        icon="📝",
        use_container_width=True,
    )
with act_col2:
    st.page_link(
        "pages/3_Urban_Intelligence.py",
        label="Explore Historical Data",
        icon="🗺️",
        use_container_width=True,
    )

col_left, col_right = st.columns([1.35, 1.0], gap="large")

with col_left:
    st.subheader("Platform Capabilities")
    st.markdown(
        """
        1. **Citizen Grievance Portal:** Submit infrastructure complaints with automated
           category suggestions, department routing, priority assessment, and estimated
           resolution timeframes.
        2. **Case Tracking & Triage:** Monitor complaint progress (`PENDING` → `ASSIGNED` →
           `IN_PROGRESS` → `RESOLVED` / `REJECTED`) with role-restricted administrator review.
        3. **Urban Intelligence:** Explore historical NYC 311 service request patterns,
           spatial hotspots, seasonal trends, and unusual activity signals.
        4. **Prediction & Evaluation Labs:** Test live grievance classification and inspect
           held-out model evaluation results and dataset summaries.
        """
    )

    st.subheader("How It Works")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="civic-panel"><strong>1. Submit &amp; Analyze</strong><br/>'
            '<span style="color:#475569;font-size:0.9rem;">Enter a complaint title, description, '
            "and location to preview automated category and priority suggestions.</span></div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="civic-panel"><strong>2. Route &amp; Track</strong><br/>'
            '<span style="color:#475569;font-size:0.9rem;">Receive a unique tracking ID, '
            "confirm or override the suggested category, and follow status updates.</span></div>",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="civic-panel"><strong>3. Explore Analytics</strong><br/>'
            '<span style="color:#475569;font-size:0.9rem;">Inspect historical NYC 311 '
            "hotspots, agency response medians, and seasonal patterns.</span></div>",
            unsafe_allow_html=True,
        )

with col_right:
    st.subheader("Portal Access")
    active_user = st.session_state.get("auth_user")
    if active_user:
        st.success(f"Signed in as **{active_user['full_name']}** (`{active_user['role']}`)")
        st.markdown(
            "Use the sidebar or quick links above to open:\n"
            "- **Citizen Portal** (submit & track complaints)\n"
            "- **Municipal Admin** (triage & update complaints — Admin role)\n"
            "- **Urban Intelligence**, **AI Prediction Lab**, **Model Performance Lab**, **Dataset Explorer**"
        )
    else:
        tab_login, tab_register = st.tabs(["Sign In", "Citizen Registration"])

        with tab_login:
            with st.form("login_form"):
                email = st.text_input("Email Address", placeholder="citizen.demo@civicpulse.local")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)
                if submitted:
                    try:
                        with get_db_session() as session:
                            user = authenticate_user(session, email, password)
                            if user:
                                st.session_state["auth_user"] = {
                                    "id": user.id,
                                    "full_name": user.full_name,
                                    "email": user.email,
                                    "role": user.role,
                                }
                                st.rerun()
                            else:
                                st.error("Invalid email or password.")
                    except Exception as exc:
                        st.error(f"Database connection error: {exc}")

            with st.expander("Sample Demonstration Account"):
                st.markdown(
                    "- **Citizen Demo:** `citizen.demo@civicpulse.local` / `CitizenDemo!2026`\n"
                    "- **Administrator:** Configured via environment variables or deployment secrets (`DEFAULT_ADMIN_EMAIL`)."
                )

        with tab_register:
            with st.form("register_form"):
                reg_name = st.text_input("Full Name")
                reg_email = st.text_input("Email Address")
                reg_pw = st.text_input("Password (min 8 characters)", type="password")
                reg_submit = st.form_submit_button("Create Citizen Account", type="primary", use_container_width=True)
                if reg_submit:
                    try:
                        with get_db_session() as session:
                            new_user = register_citizen(session, reg_name, reg_email, reg_pw)
                            st.session_state["auth_user"] = {
                                "id": new_user.id,
                                "full_name": new_user.full_name,
                                "email": new_user.email,
                                "role": new_user.role,
                            }
                        st.success("Citizen account created. You are now signed in.")
                        st.rerun()
                    except ValueError as ve:
                        st.warning(str(ve))
                    except Exception as exc:
                        st.error(f"Registration failed: {exc}")

st.divider()
with st.expander("About & Project Credits"):
    st.markdown(
        "CivicPulse AI is an **academic prototype** for public grievance management and "
        "urban analytics built on public NYC 311 Open Data (`erm2-nwe9`). It is not affiliated "
        "with New York City 311 or any official government agency. All predicted categories and "
        "resolution timeframes are statistical estimates, not guaranteed service-level deadlines."
    )
    st.markdown(
        "- **Project author:** Narinder Thakur\n"
        "- **Programme:** B.Tech Computer Science and Engineering\n"
        "- **Mentor:** Tushar Sir\n"
        "- **Institute:** Falcon Technologies, Mohali\n"
        "- **University:** Rayat Bahra University, Mohali"
    )
