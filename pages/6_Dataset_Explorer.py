"""
Module G: Dataset Explorer — Searchable Preview, Data Dictionary & EDA.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from components.theme import apply_civic_theme, render_sidebar_auth_status  # noqa: E402
from config.settings import EVAL_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR, SCREENSHOTS_DIR  # noqa: E402

st.set_page_config(page_title="Dataset Explorer — CivicPulse AI", layout="wide")
apply_civic_theme()
render_sidebar_auth_status()

st.title("Dataset Explorer & Audit Summary")
st.caption(
    "Primary Dataset: NYC 311 Service Requests (`erm2-nwe9`), 2024 Full-Year Stratified Sample "
    "(75,000 records). License: Open Data Commons Open Database License (ODbL)."
)


@st.cache_data
def load_cleaned():
    return pd.read_parquet(PROCESSED_DATA_DIR / "nyc_311_cleaned.parquet")


@st.cache_data
def load_audit():
    p = EVAL_DIR / "dataset_audit.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


df = load_cleaned()
audit = load_audit()

tab_prev, tab_dict, tab_eda = st.tabs([
    "Searchable Dataset Preview",
    "Data Dictionary & Missingness",
    "EDA Figures (300 DPI)",
])

with tab_prev:
    c1, c2 = st.columns(2)
    b_sel = c1.selectbox("Filter Borough", ["ALL"] + sorted(df["borough"].unique().tolist()))
    cat_sel = c2.selectbox("Filter Category", ["ALL"] + sorted(df["target_category"].unique().tolist()))

    view = df.copy()
    if b_sel != "ALL":
        view = view[view["borough"] == b_sel]
    if cat_sel != "ALL":
        view = view[view["target_category"] == cat_sel]

    st.write(f"Showing top 500 of **{len(view):,}** matching records.")
    preview_cols = [
        "unique_key", "created_date", "agency", "target_category",
        "descriptor", "location_type", "borough", "status", "resolution_hours"
    ]
    st.dataframe(view[preview_cols].head(500), hide_index=True, use_container_width=True)
    csv_out = view[preview_cols].head(5000).to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Filtered Sample (up to 5,000 rows, ODbL)",
        data=csv_out,
        file_name="nyc_311_filtered_sample.csv",
        mime="text/csv",
    )

with tab_dict:
    if audit and "missing_summary" in audit:
        miss_rows = [
            {
                "Column": col,
                "Dtype": info["dtype"],
                "Null Count": info["null_count"],
                "Null %": info["null_pct"],
                "Unique Values": info["nunique"],
            }
            for col, info in audit["missing_summary"].items()
        ]
        st.dataframe(pd.DataFrame(miss_rows), hide_index=True, use_container_width=True)
    else:
        st.info("Audit summary JSON not found.")

with tab_eda:
    eda_dir = SCREENSHOTS_DIR / "eda"
    if eda_dir.exists():
        imgs = sorted(eda_dir.glob("*.png"))
        for i in range(0, len(imgs), 2):
            cols = st.columns(2)
            for j, col in enumerate(cols):
                if i + j < len(imgs):
                    clean_caption = imgs[i + j].stem.replace("_", " ").title()
                    col.image(str(imgs[i + j]), caption=clean_caption, use_container_width=True)
