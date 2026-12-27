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
    page_title="CivicPulse AI — Urban Grievance Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_civic_theme()
render_sidebar_auth_status()

st.markdown(
    """
    <div class="civic-banner">
        <h1>CivicPulse AI — Intelligent Public Grievance &amp; Urban Problem Analytics</h1>
        <p>
            An end-to-end Data Science, Machine Learning, NLP, and Deep Learning decision-support
            platform built on 75,000 real-world NYC 311 municipal service request records.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="civic-disclaimer">
        <strong>Academic Prototype Notice:</strong> CivicPulse AI is an eighth-semester B.Tech
        Computer Science &amp; Engineering major project. It is not affiliated with New York City 311
        or any official government agency. All ML duration estimates are statistical predictions,
        not guaranteed service-level deadlines.
    </div>
    """,
    unsafe_allow_html=True,
)

col_left, col_right = st.columns([1.35, 1.0], gap="large")

with col_left:
    st.subheader("Platform Capabilities")
    st.markdown(
        """
        1. **Citizen Grievance Registration:** Submit urban infrastructure complaints with automated
           ML category suggestions, TF-IDF keyword extraction, department routing, and estimated
           resolution duration.
        2. **Municipal Administration Console:** Role-based triage queue with search, status
           lifecycle tracking (`PENDING` → `ASSIGNED` → `IN_PROGRESS` → `RESOLVED` / `REJECTED`),
           department assignment, and priority overrides.
        3. **Urban Intelligence & Hotspot Mapping:** K-Means and DBSCAN spatial clustering,
           Isolation Forest anomaly detection, and monthly/seasonal trend analytics.
        4. **AI & Model Performance Laboratories:** Live inference testing and transparent
           evaluation metrics across Supervised ML, NLP, Unsupervised ML, and Keras Deep Learning.
        """
    )

    st.subheader("How the System Works")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="civic-panel"><strong>1. Intake &amp; NLP</strong><br/>'
            '<span style="color:#475569;font-size:0.9rem;">Citizen submits a complaint; NLTK '
            "lemmatization and TF-IDF N-grams extract key problem signals.</span></div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="civic-panel"><strong>2. ML Inference</strong><br/>'
            '<span style="color:#475569;font-size:0.9rem;">Saved Scikit-learn pipelines '
            "predict category, department, and log-transformed resolution hours.</span></div>",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="civic-panel"><strong>3. Civic Analytics</strong><br/>'
            '<span style="color:#475569;font-size:0.9rem;">PostgreSQL persists live records; '
            "spatial clustering and anomaly detection surface urban hotspots.</span></div>",
            unsafe_allow_html=True,
        )

with col_right:
    st.subheader("Portal Access")
    active_user = st.session_state.get("auth_user")
    if active_user:
        st.success(f"Authenticated as **{active_user['full_name']}** (`{active_user['role']}`)")
        st.markdown(
            "Use the sidebar navigation to open:\n"
            "- **Citizen Portal** (register & track complaints)\n"
            "- **Municipal Admin** (triage & resolve complaints — Admin role)\n"
            "- **Urban Intelligence**, **AI Prediction Lab**, **Model Performance Lab**, **Dataset Explorer**"
        )
    else:
        tab_login, tab_register = st.tabs(["Sign In", "Citizen Registration"])

        with tab_login:
            with st.form("login_form"):
                email = st.text_input("Email Address", placeholder="citizen.demo@civicpulse.local")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign In", use_container_width=True)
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

            with st.expander("Safe Demonstration Accounts"):
                st.markdown(
                    "- **Citizen Demo:** `citizen.demo@civicpulse.local` / `CitizenDemo!2026`\n"
                    "- **Administrator:** Configured via `.env` (`DEFAULT_ADMIN_EMAIL`)"
                )

        with tab_register:
            with st.form("register_form"):
                reg_name = st.text_input("Full Name")
                reg_email = st.text_input("Email Address")
                reg_pw = st.text_input("Password (min 8 characters)", type="password")
                reg_submit = st.form_submit_button("Create Citizen Account", use_container_width=True)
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
