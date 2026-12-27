"""
Phase 2: Reproducible Data Preprocessing, Feature Engineering, and EDA
for CivicPulse AI.

Generates:
- data/processed/nyc_311_cleaned.parquet
- 6 high-resolution (300 DPI) EDA figures in documentation/screenshots/eda/
- documentation/evaluation_results/eda_summary.json
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import EVAL_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR, SCREENSHOTS_DIR  # noqa: E402
from src.preprocessing.pipeline import (  # noqa: E402
    clean_raw_grievances,
    engineer_registration_features,
    map_top_categories,
)

# CivicPulse AI Editorial Palette (Charcoal, Slate, Teal, Amber)
PALETTE_PRIMARY = "#0F766E"   # Deep Teal
PALETTE_ACCENT = "#D97706"    # Restrained Amber
PALETTE_DARK = "#1E293B"      # Charcoal Slate
PALETTE_MUTED = "#64748B"     # Muted Slate
sns.set_theme(style="whitegrid", font_scale=1.05)


def run_phase2() -> None:
    raw_path = RAW_DATA_DIR / "nyc_311_raw.csv"
    df_raw = pd.read_csv(raw_path, low_memory=False)
    print(f"Loaded raw dataset: {df_raw.shape}")

    df_clean = clean_raw_grievances(df_raw)
    df_feat = engineer_registration_features(df_clean)
    df_feat["target_category"], top_12 = map_top_categories(df_feat["complaint_type"], top_n=12)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_parquet = PROCESSED_DATA_DIR / "nyc_311_cleaned.parquet"
    df_feat.to_parquet(out_parquet, index=False)
    print(f"Saved cleaned dataset to {out_parquet} ({len(df_feat):,} rows)")

    eda_dir = SCREENSHOTS_DIR / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Complaint Category Distribution (Top 12 + Other)
    fig, ax = plt.subplots(figsize=(10, 6))
    cat_counts = df_feat["target_category"].value_counts().sort_values(ascending=True)
    colors = [PALETTE_MUTED if idx == "Other" else PALETTE_PRIMARY for idx in cat_counts.index]
    cat_counts.plot(kind="barh", ax=ax, color=colors)
    ax.set_title("Complaint Category Distribution (Top 12 Types + Other)", fontweight="bold", color=PALETTE_DARK)
    ax.set_xlabel("Number of Complaints")
    ax.set_ylabel("Category")
    for i, v in enumerate(cat_counts.values):
        ax.text(v + 150, i, f"{v:,}", va="center", fontsize=9, color=PALETTE_DARK)
    plt.tight_layout()
    plt.savefig(eda_dir / "01_complaint_category_distribution.png", dpi=300)
    plt.close()

    # 2. Missing Value Analysis (Raw Data)
    missing_pct = (df_raw.isna().mean() * 100).sort_values(ascending=True)
    missing_pct = missing_pct[missing_pct > 0]
    fig, ax = plt.subplots(figsize=(9, 5))
    missing_pct.plot(kind="barh", ax=ax, color=PALETTE_ACCENT)
    ax.set_title("Missing Value Percentage by Column (Raw Dataset)", fontweight="bold", color=PALETTE_DARK)
    ax.set_xlabel("Missing Percentage (%)")
    for i, v in enumerate(missing_pct.values):
        ax.text(v + 0.15, i, f"{v:.2f}%", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(eda_dir / "02_missing_values_summary.png", dpi=300)
    plt.close()

    # 3. Resolution Duration Distribution (Capped <= 720h / 30 days & Log1p)
    res_valid = df_feat["resolution_hours"].dropna()
    res_capped = res_valid[res_valid <= 720]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist(res_capped, bins=40, color=PALETTE_PRIMARY, edgecolor="white")
    axes[0].set_title("Resolution Duration (<= 720 Hours)", fontweight="bold", color=PALETTE_DARK)
    axes[0].set_xlabel("Resolution Hours")
    axes[0].set_ylabel("Frequency")

    axes[1].hist(np.log1p(res_valid), bins=40, color=PALETTE_DARK, edgecolor="white")
    axes[1].set_title("Log-Transformed Resolution Duration: log1p(Hours)", fontweight="bold", color=PALETTE_DARK)
    axes[1].set_xlabel("log1p(Resolution Hours)")
    axes[1].set_ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(eda_dir / "03_resolution_duration_distribution.png", dpi=300)
    plt.close()

    # 4. Monthly & Seasonal Trends
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    monthly = df_feat.groupby("month").size()
    axes[0].plot(monthly.index, monthly.values, marker="o", color=PALETTE_PRIMARY, linewidth=2.2)
    axes[0].set_title("Sampled Monthly Complaint Volume (2024)", fontweight="bold", color=PALETTE_DARK)
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Record Count")
    axes[0].set_xticks(range(1, 13))

    season_order = ["Winter", "Spring", "Summer", "Autumn"]
    season_counts = df_feat["season"].value_counts().reindex(season_order)
    season_counts.plot(kind="bar", ax=axes[1], color=[PALETTE_DARK, PALETTE_PRIMARY, PALETTE_ACCENT, PALETTE_MUTED])
    axes[1].set_title("Complaint Distribution by Season", fontweight="bold", color=PALETTE_DARK)
    axes[1].set_xlabel("Season")
    axes[1].set_ylabel("Record Count")
    axes[1].tick_params(axis="x", rotation=0)
    plt.tight_layout()
    plt.savefig(eda_dir / "04_monthly_seasonal_trends.png", dpi=300)
    plt.close()

    # 5. Borough & Agency Performance
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    borough_counts = df_feat["borough"].value_counts().sort_values(ascending=True)
    borough_counts.plot(kind="barh", ax=axes[0], color=PALETTE_PRIMARY)
    axes[0].set_title("Complaints by Borough", fontweight="bold", color=PALETTE_DARK)
    axes[0].set_xlabel("Count")

    top_ag = df_feat["agency"].value_counts().head(8).index
    ag_med = (
        df_feat[df_feat["agency"].isin(top_ag)]
        .groupby("agency")["resolution_hours"]
        .median()
        .sort_values(ascending=True)
    )
    ag_med.plot(kind="barh", ax=axes[1], color=PALETTE_ACCENT)
    axes[1].set_title("Median Resolution Hours (Top 8 Agencies)", fontweight="bold", color=PALETTE_DARK)
    axes[1].set_xlabel("Median Resolution Hours")
    plt.tight_layout()
    plt.savefig(eda_dir / "05_borough_and_agency_performance.png", dpi=300)
    plt.close()

    # 6. Correlation Heatmap
    num_cols = [
        "latitude", "longitude", "created_hour", "day_of_week",
        "month", "is_weekend", "desc_char_len", "desc_word_count", "resolution_hours"
    ]
    corr = df_feat[num_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="YlGnBu", ax=ax, square=True)
    ax.set_title("Correlation Matrix of Numerical & Target Features", fontweight="bold", color=PALETTE_DARK)
    plt.tight_layout()
    plt.savefig(eda_dir / "06_correlation_heatmap.png", dpi=300)
    plt.close()

    summary = {
        "cleaned_rows": int(len(df_feat)),
        "top_12_categories": top_12,
        "target_category_counts": df_feat["target_category"].value_counts().to_dict(),
        "borough_counts": df_feat["borough"].value_counts().to_dict(),
        "season_counts": df_feat["season"].value_counts().to_dict(),
        "agency_median_resolution_hours": {
            k: round(float(v), 2) for k, v in ag_med.to_dict().items()
        },
        "resolution_hours_summary": {
            "count": int(res_valid.shape[0]),
            "median": round(float(res_valid.median()), 2),
            "mean": round(float(res_valid.mean()), 2),
            "p90": round(float(np.percentile(res_valid, 90)), 2),
            "p95": round(float(np.percentile(res_valid, 95)), 2),
            "p99": round(float(np.percentile(res_valid, 99)), 2),
        },
        "figures_generated": [
            "01_complaint_category_distribution.png",
            "02_missing_values_summary.png",
            "03_resolution_duration_distribution.png",
            "04_monthly_seasonal_trends.png",
            "05_borough_and_agency_performance.png",
            "06_correlation_heatmap.png",
        ],
    }
    (EVAL_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Phase 2 EDA complete. 6 figures saved at 300 DPI.")


if __name__ == "__main__":
    run_phase2()
