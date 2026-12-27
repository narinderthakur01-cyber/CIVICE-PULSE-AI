"""
Module E: AI Prediction Laboratory — Live Inference & NLP Preprocessing Demo.
Uses actual saved Joblib models; never retrains on Streamlit reruns.
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from components.theme import apply_civic_theme, render_sidebar_auth_status  # noqa: E402
from src.inference.predictor import CivicPulsePredictor  # noqa: E402

st.set_page_config(page_title="AI Prediction Lab — CivicPulse AI", layout="wide")
apply_civic_theme()
render_sidebar_auth_status()

st.title("AI Prediction & NLP Laboratory")
st.caption("Interactive demonstration using saved Scikit-learn and NLTK pipelines (CPU inference).")


@st.cache_resource
def load_predictor() -> CivicPulsePredictor:
    return CivicPulsePredictor()


predictor = load_predictor()
if not predictor.is_ready():
    st.error("Saved models not found in `models/`. Run Phase 3 training first.")
    st.stop()

with st.form("ai_lab_form"):
    c1, c2 = st.columns([1.4, 1.0])
    with c1:
        sample_title = st.text_input("Grievance Title", value="Blocked driveway near corner")
        sample_desc = st.text_area(
            "Grievance Description",
            value="Vehicle blocking residential driveway access and sidewalk since early morning.",
            height=100,
        )
    with c2:
        borough = st.selectbox("Borough", ["BROOKLYN", "QUEENS", "MANHATTAN", "BRONX", "STATEN ISLAND"])
        location_type = st.selectbox(
            "Premise Type",
            ["Street/Sidewalk", "Residential Building", "Commercial", "Park/Playground", "Highway", "Unspecified"],
        )
        hour = st.slider("Submission Hour (0-23)", 0, 23, 14)

    run_btn = st.form_submit_button("Run Live Model Inference", type="primary")

if run_btn:
    if not sample_title.strip() and not sample_desc.strip():
        st.warning("Please enter a title or description.")
    else:
        res = predictor.predict(
            title=sample_title,
            description=sample_desc,
            borough=borough,
            location_type=location_type,
            hour=hour,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted Category", res["predicted_category"])
        m2.metric("Confidence", f"{res['confidence']*100:.1f}%" if res["confidence"] else "N/A")
        m3.metric("Est. Resolution", f"{res['predicted_duration_hours']:.1f} hrs")
        m4.metric("Suggested Agency", res["suggested_agency"])

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Top-3 Category Probabilities")
            if res["top_probabilities"]:
                st.dataframe(
                    pd.DataFrame(res["top_probabilities"], columns=["Category", "Probability"]),
                    hide_index=True,
                    use_container_width=True,
                )
            st.subheader("Rule-Based Priority Assessment")
            st.write(f"**Priority:** `{res['priority']}` ({res['priority_method']})")
            for r in res["priority_reasons"]:
                st.markdown(f"- {r}")

        with col_b:
            st.subheader("NLP Text Processing & Keywords")
            st.markdown(f"**Normalized & Lemmatized Tokens:** `{res['processed_text']}`")
            if res["keywords"]:
                kw_df = pd.DataFrame(res["keywords"], columns=["TF-IDF Keyword / N-gram", "Weight"])
                st.dataframe(kw_df, hide_index=True, use_container_width=True)
            else:
                st.info("No vocabulary keywords matched.")
