"""
Module F: Model Performance Laboratory — Experimental Metrics & Artifacts.
All metrics originate strictly from saved JSON evaluation files and 300 DPI figures.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from components.theme import apply_civic_theme, render_sidebar_auth_status  # noqa: E402
from config.settings import EVAL_DIR, SCREENSHOTS_DIR  # noqa: E402

st.set_page_config(page_title="Model Performance Lab — CivicPulse AI", layout="wide")
apply_civic_theme()
render_sidebar_auth_status()

st.title("Model Performance Laboratory")
st.caption("Genuine held-out evaluation metrics and 300 DPI experimental artifacts.")


@st.cache_data
def load_json_artifact(filename: str):
    p = EVAL_DIR / filename
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


audit = load_json_artifact("dataset_audit.json")
sup = load_json_artifact("supervised_ml_results.json")
unsup = load_json_artifact("unsupervised_ml_results.json")
nlp = load_json_artifact("nlp_results.json")
dl = load_json_artifact("deep_learning_results.json")

tab_sup, tab_nlp, tab_dl, tab_unsup = st.tabs([
    "Supervised ML (Classification & Regression)",
    "NLP Benchmark",
    "Deep Learning (ANN & Neural Text)",
    "Unsupervised Clustering & PCA",
])

with tab_sup:
    if not sup:
        st.info("Supervised ML evaluation results not found yet.")
    else:
        st.subheader("A. Complaint Category Classification (Held-Out 20% Stratified Test Set)")
        clf_df = pd.DataFrame(sup["classification"]["models"])
        st.dataframe(clf_df, hide_index=True, use_container_width=True)

        c1, c2 = st.columns(2)
        cm_img = SCREENSHOTS_DIR / "supervised_ml" / "01_classification_confusion_matrix.png"
        comp_img = SCREENSHOTS_DIR / "supervised_ml" / "02_classification_model_comparison.png"
        if cm_img.exists():
            c1.image(str(cm_img), caption="Confusion Matrix (Tuned Logistic Regression)", use_container_width=True)
        if comp_img.exists():
            c2.image(str(comp_img), caption="Classification Model Comparison", use_container_width=True)

        st.divider()
        st.subheader("B. Resolution Duration Regression (Temporal 80/20 Split, log1p Target)")
        reg_df = pd.DataFrame(sup["regression"]["models"])
        st.dataframe(reg_df, hide_index=True, use_container_width=True)

        r1, r2 = st.columns(2)
        res_img = SCREENSHOTS_DIR / "supervised_ml" / "03_regression_residuals_and_fit.png"
        rcomp_img = SCREENSHOTS_DIR / "supervised_ml" / "04_regression_model_comparison.png"
        if res_img.exists():
            r1.image(str(res_img), caption="Residual Distribution & Actual vs. Predicted", use_container_width=True)
        if rcomp_img.exists():
            r2.image(str(rcomp_img), caption="Regression Model Error Comparison", use_container_width=True)

with tab_nlp:
    if not nlp:
        st.info("NLP evaluation results not found yet.")
    else:
        st.subheader("Text-Only Classification: Bag of Words vs. TF-IDF N-grams")
        st.dataframe(pd.DataFrame(nlp["models"]), hide_index=True, use_container_width=True)
        nlp_img = SCREENSHOTS_DIR / "nlp" / "01_nlp_model_comparison.png"
        if nlp_img.exists():
            st.image(str(nlp_img), caption="NLP Model Comparison", use_container_width=True)
        st.subheader("Sample Text Normalization & TF-IDF Keyword Extraction")
        examples_rows = [
            {
                "Raw Text": ex["raw_text"],
                "Processed Text": ex["processed_text"],
                "Actual Category": ex["actual_category"],
                "Top TF-IDF Keywords": ", ".join(
                    [f"{kw} ({score:.2f})" for kw, score in ex.get("top_keywords", [])]
                ),
            }
            for ex in nlp["preprocessing_examples"]
        ]
        st.dataframe(pd.DataFrame(examples_rows), hide_index=True, use_container_width=True)

with tab_dl:
    if not dl:
        st.info("Deep Learning evaluation results not found yet.")
    else:
        st.subheader("Keras Deep Learning Models vs. Traditional ML")
        ann = dl["ann"]
        ntxt = dl["neural_text"]
        dl_table = pd.DataFrame([
            {
                "Model": ann["model"],
                "Accuracy": ann["accuracy"],
                "Weighted F1": ann["f1_weighted"],
                "Macro F1": ann["f1_macro"],
                "Epochs": ann["epochs_trained"],
                "Train Time (s)": ann["train_seconds"],
            },
            {
                "Model": ntxt["model"],
                "Accuracy": ntxt["accuracy"],
                "Weighted F1": ntxt["f1_weighted"],
                "Macro F1": ntxt["f1_macro"],
                "Epochs": ntxt["epochs_trained"],
                "Train Time (s)": ntxt["train_seconds"],
            },
        ])
        st.dataframe(dl_table, hide_index=True, use_container_width=True)
        st.info(ntxt.get("lstm_justification_note", ""))

        d1, d2 = st.columns(2)
        ann_img = SCREENSHOTS_DIR / "deep_learning" / "01_ann_training_curves.png"
        txt_img = SCREENSHOTS_DIR / "deep_learning" / "02_neural_text_training_curves.png"
        if ann_img.exists():
            d1.image(str(ann_img), caption="Feedforward ANN Training & Validation Curves", use_container_width=True)
        if txt_img.exists():
            d2.image(str(txt_img), caption="Neural Text Classifier Training & Validation Curves", use_container_width=True)

        cmp_img = SCREENSHOTS_DIR / "deep_learning" / "03_ml_vs_dl_comparison.png"
        if cmp_img.exists():
            st.image(str(cmp_img), caption="Traditional ML vs. Deep Learning Comparison", use_container_width=True)

        with st.expander("Keras Model Architecture Summaries"):
            st.code(ann["architecture_summary"], language="text")
            st.code(ntxt["architecture_summary"], language="text")

with tab_unsup:
    if not unsup:
        st.info("Unsupervised ML evaluation results not found yet.")
    else:
        u1, u2, u3 = st.columns(3)
        u1.metric("Optimal K-Means k", unsup["kmeans"]["best_k"])
        u2.metric("Best Silhouette Score", unsup["kmeans"]["best_silhouette"])
        u3.metric("DBSCAN Dense Clusters", unsup["dbscan"]["clusters_found"])

        k_img = SCREENSHOTS_DIR / "unsupervised_ml" / "01_kmeans_elbow_and_silhouette.png"
        s_img = SCREENSHOTS_DIR / "unsupervised_ml" / "02_spatial_hotspot_clusters.png"
        p_img = SCREENSHOTS_DIR / "unsupervised_ml" / "03_pca_and_anomaly_detection.png"
        c1, c2 = st.columns(2)
        if k_img.exists():
            c1.image(str(k_img), caption="K-Means Elbow & Silhouette", use_container_width=True)
        if s_img.exists():
            c2.image(str(s_img), caption="K-Means vs DBSCAN Spatial Hotspots", use_container_width=True)
        if p_img.exists():
            st.image(str(p_img), caption="PCA Projection & Isolation Forest Anomaly Signals", use_container_width=True)
