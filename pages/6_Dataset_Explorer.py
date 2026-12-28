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
from src.database.connection import get_db_session  # noqa: E402
from src.database.models import HistoricalGrievance  # noqa: E402

st.set_page_config(page_title="Dataset Explorer — CivicPulse AI", layout="wide")
apply_civic_theme()
render_sidebar_auth_status()

st.title("Dataset Explorer & Audit Summary")


@st.cache_data
def load_cleaned():
    parquet_path = PROCESSED_DATA_DIR / "nyc_311_cleaned.parquet"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path), "parquet"
    try:
        with get_db_session() as session:
            rows = session.query(HistoricalGrievance).limit(10000).all()
            if not rows:
                return pd.DataFrame(), "missing"
            df_db = pd.DataFrame([
                {
                    "unique_key": r.unique_key,
                    "created_date": r.created_date,
                    "agency": r.agency,
                    "target_category": r.target_category,
                    "descriptor": r.descriptor,
                    "location_type": r.location_type,
                    "borough": r.borough,
                    "status": r.status,
                    "resolution_hours": r.resolution_hours,
                }
                for r in rows
            ])
            return df_db, "postgres"
    except Exception:
        return pd.DataFrame(), "missing"


@st.cache_data
def load_audit():
    p = EVAL_DIR / "dataset_audit.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


df, data_source = load_cleaned()
audit = load_audit()

if data_source == "parquet":
    st.caption(
        f"Primary Dataset: NYC 311 Service Requests (`erm2-nwe9`), 2024 Full-Year Stratified Sample "
        f"({len(df):,} records). License: Open Data Commons Open Database License (ODbL)."
    )
elif data_source == "postgres":
    st.caption(
        f"Dataset Sample: NYC 311 Service Requests (`erm2-nwe9`), {len(df):,} seeded records from PostgreSQL. "
        "License: Open Data Commons Open Database License (ODbL)."
    )
else:
    st.caption(
        "Primary Dataset: NYC 311 Service Requests (`erm2-nwe9`). License: Open Data Commons Open Database License (ODbL)."
    )

tab_prev, tab_dict, tab_eda = st.tabs([
    "Searchable Dataset Preview",
    "Data Dictionary & Missingness",
    "EDA Figures (300 DPI)",
])

with tab_prev:
    if df.empty:
        st.info(
            "Dataset preview is unavailable because `data/processed/nyc_311_cleaned.parquet` is not present "
            "and no historical records are seeded in PostgreSQL. See `RUN_AND_DEPLOY.md` to acquire the dataset."
        )
    else:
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
