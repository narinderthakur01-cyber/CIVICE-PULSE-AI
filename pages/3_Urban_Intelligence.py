"""
Module D: Urban Intelligence Dashboard — Spatial Hotspots, Trends & Anomalies.
Clearly distinguishes Historical NYC 311 Data from Live Registered Complaints.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import pydeck as pdk
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from components.theme import apply_civic_theme, render_sidebar_auth_status  # noqa: E402
from config.settings import EVAL_DIR, MODELS_DIR, PROCESSED_DATA_DIR  # noqa: E402
from src.database.connection import get_db_session  # noqa: E402
from src.database.models import HistoricalGrievance  # noqa: E402
from src.preprocessing.pipeline import SEASON_MAP  # noqa: E402

st.set_page_config(page_title="Urban Intelligence — CivicPulse AI", layout="wide")
apply_civic_theme()
render_sidebar_auth_status()

st.title("Urban Intelligence & Hotspot Analytics")


@st.cache_data
def load_historical_data():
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
                    "closed_date": r.closed_date,
                    "agency": r.agency,
                    "complaint_type": r.complaint_type,
                    "target_category": r.target_category,
                    "descriptor": r.descriptor,
                    "location_type": r.location_type,
                    "borough": r.borough,
                    "latitude": r.latitude,
                    "longitude": r.longitude,
                    "status": r.status,
                    "resolution_hours": r.resolution_hours,
                }
                for r in rows
            ])
            df_db["created_date"] = pd.to_datetime(df_db["created_date"])
            df_db["month"] = df_db["created_date"].dt.month
            df_db["season"] = df_db["month"].map(SEASON_MAP)
            return df_db, "postgres"
    except Exception:
        return pd.DataFrame(), "missing"


@st.cache_resource
def load_kmeans():
    path = MODELS_DIR / "kmeans_hotspots.joblib"
    return joblib.load(path) if path.exists() else None


@st.cache_data
def load_unsup_results():
    path = EVAL_DIR / "unsupervised_ml_results.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


df, data_source = load_historical_data()
if df.empty:
    st.warning(
        "Historical NYC 311 data is not available yet in `data/processed/nyc_311_cleaned.parquet` "
        "or the `historical_grievances` database table. See `RUN_AND_DEPLOY.md` to acquire and "
        "preprocess the dataset or seed the database."
    )
    st.stop()

source_label = (
    f"Historical NYC 311 Service Requests (2024 stratified sample, {len(df):,} records from Parquet)."
    if data_source == "parquet"
    else f"Historical NYC 311 Service Requests (sample of {len(df):,} records from PostgreSQL)."
)
st.caption(
    f"Source: {source_label} "
    "Note: Complaint density reflects reported issues and is influenced by population density and reporting behavior."
)
km_bundle = load_kmeans()
unsup_res = load_unsup_results()

# Sidebar / Top Filters
f1, f2, f3 = st.columns(3)
sel_borough = f1.selectbox("Borough", ["ALL"] + sorted(df["borough"].unique().tolist()))
sel_cat = f2.selectbox("Category", ["ALL"] + sorted(df["target_category"].unique().tolist()))
sel_agency = f3.selectbox("Agency", ["ALL"] + sorted(df["agency"].unique().tolist()))

filtered = df.copy()
if sel_borough != "ALL":
    filtered = filtered[filtered["borough"] == sel_borough]
if sel_cat != "ALL":
    filtered = filtered[filtered["target_category"] == sel_cat]
if sel_agency != "ALL":
    filtered = filtered[filtered["agency"] == sel_agency]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Filtered Historical Records", f"{len(filtered):,}")
k2.metric("Valid Geocoordinates", f"{int(filtered['latitude'].notna().sum()):,}")
med_res = filtered["resolution_hours"].median()
k3.metric("Median Resolution", f"{med_res:.1f} hrs" if pd.notna(med_res) else "N/A")
k4.metric("Unique Agencies", int(filtered["agency"].nunique()))

tab_map, tab_trends, tab_anomalies = st.tabs([
    "Geospatial Hotspots (K-Means & Density)",
    "Monthly, Seasonal & Agency Trends",
    "Isolation Forest Anomaly Signals",
])

with tab_map:
    geo_df = filtered.dropna(subset=["latitude", "longitude"]).copy()
    if len(geo_df) > 8000:
        geo_df = geo_df.sample(8000, random_state=42)

    if geo_df.empty:
        st.info("No valid geographical coordinates for this filter.")
    else:
        if km_bundle is not None:
            scaled = km_bundle["scaler"].transform(geo_df[["latitude", "longitude"]].values)
            geo_df["cluster"] = km_bundle["kmeans"].predict(scaled)
        else:
            geo_df["cluster"] = 0

        map_mode = st.radio("Map Layer", ["Heatmap Density", "K-Means Spatial Clusters"], horizontal=True)
        view_state = pdk.ViewState(
            latitude=float(geo_df["latitude"].mean()),
            longitude=float(geo_df["longitude"].mean()),
            zoom=10.2,
            pitch=0,
        )
        if map_mode == "Heatmap Density":
            layer = pdk.Layer(
                "HeatmapLayer",
                data=geo_df[["latitude", "longitude"]],
                get_position="[longitude, latitude]",
                radiusPixels=35,
            )
        else:
            palette = [
                [15, 118, 110, 170],
                [217, 119, 6, 170],
                [30, 41, 59, 170],
                [37, 99, 235, 170],
                [220, 38, 38, 170],
                [124, 58, 237, 170],
                [5, 150, 105, 170],
                [234, 88, 12, 170],
                [14, 116, 144, 170],
                [100, 116, 139, 170],
            ]
            geo_df["color"] = geo_df["cluster"].apply(lambda c: palette[int(c) % len(palette)])
            layer = pdk.Layer(
                "ScatterplotLayer",
                data=geo_df[["latitude", "longitude", "color", "target_category", "borough"]],
                get_position="[longitude, latitude]",
                get_fill_color="color",
                get_radius=65,
                pickable=True,
            )
        st.pydeck_chart(
            pdk.Deck(
                map_style="dark",
                layers=[layer],
                initial_view_state=view_state,
                tooltip={"text": "{target_category} ({borough})"},
            )
        )

with tab_trends:
    c1, c2 = st.columns(2)
    monthly = filtered.groupby("month").size().reset_index(name="Count")
    fig_m = px.line(monthly, x="month", y="Count", markers=True, title="Monthly Grievance Volume (2024)", labels={"month": "Month"}, color_discrete_sequence=["#0F766E"])
    c1.plotly_chart(fig_m, use_container_width=True)

    seasonal = filtered.groupby("season").size().reindex(["Winter", "Spring", "Summer", "Autumn"]).reset_index(name="Count")
    fig_s = px.bar(seasonal, x="season", y="Count", title="Seasonal Distribution", labels={"season": "Season"}, color_discrete_sequence=["#D97706"])
    c2.plotly_chart(fig_s, use_container_width=True)

    ag_perf = (
        filtered.groupby("agency")["resolution_hours"]
        .agg(["count", "median"])
        .reset_index()
        .sort_values("count", ascending=False)
        .head(10)
    )
    fig_ag = px.bar(
        ag_perf, x="agency", y="median", hover_data=["count"],
        title="Median Resolution Hours by Top Agencies",
        labels={"agency": "Agency", "median": "Median Resolution (hrs)"},
        color_discrete_sequence=["#1E293B"],
    )
    st.plotly_chart(fig_ag, use_container_width=True)

with tab_anomalies:
    st.subheader("Isolation Forest Anomaly Detection Signals")
    st.caption(
        "Anomalies represent unusual borough-day complaint volume, category diversity, or resolution spikes "
        "requiring municipal investigation—not confirmed emergencies."
    )
    if unsup_res and "isolation_forest" in unsup_res:
        iso_info = unsup_res["isolation_forest"]
        a1, a2 = st.columns(2)
        a1.metric("Borough-Day Profiles Evaluated", iso_info["profiles_evaluated"])
        a2.metric("Anomalous Profiles Flagged (5%)", iso_info["anomalies_flagged"])
        anom_df = pd.DataFrame(iso_info["top_anomalies"]).rename(columns={
            "created_day": "Date",
            "borough": "Borough",
            "complaint_count": "Sampled Count",
            "unique_categories": "Unique Categories",
            "median_res_hours": "Median Resolution (hrs)",
            "anomaly_score": "Anomaly Score",
        })
        anom_df["Median Resolution (hrs)"] = anom_df["Median Resolution (hrs)"].round(2)
        anom_df["Anomaly Score"] = anom_df["Anomaly Score"].round(4)
        st.dataframe(anom_df, hide_index=True, use_container_width=True)
    else:
        st.info("Run Phase 4 unsupervised learning to populate anomaly detection results.")
