"""
Phase 1: Dataset Audit Script for CivicPulse AI.
Inspects data/raw/nyc_311_raw.csv and exports structured audit metrics
to documentation/evaluation_results/dataset_audit.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import EVAL_DIR, RAW_DATA_DIR  # noqa: E402


def run_audit() -> dict:
    raw_path = RAW_DATA_DIR / "nyc_311_raw.csv"
    df = pd.read_csv(raw_path, low_memory=False)

    df["created_date_dt"] = pd.to_datetime(df["created_date"], errors="coerce")
    df["closed_date_dt"] = pd.to_datetime(df["closed_date"], errors="coerce")
    df["resolution_hours"] = (
        df["closed_date_dt"] - df["created_date_dt"]
    ).dt.total_seconds() / 3600.0

    missing_summary = {}
    for col in df.columns:
        if col.endswith("_dt") or col == "resolution_hours":
            continue
        null_count = int(df[col].isna().sum())
        missing_summary[col] = {
            "null_count": null_count,
            "null_pct": round(null_count / len(df) * 100, 2),
            "nunique": int(df[col].nunique(dropna=True)),
            "dtype": str(df[col].dtype),
        }

    top_complaints = df["complaint_type"].value_counts().head(20).to_dict()
    top_agencies = df["agency"].value_counts().head(15).to_dict()
    borough_counts = df["borough"].fillna("MISSING").value_counts().to_dict()
    status_counts = df["status"].fillna("MISSING").value_counts().to_dict()

    valid_coords = df["latitude"].notna() & df["longitude"].notna()
    nyc_bbox = (
        valid_coords
        & df["latitude"].between(40.47, 40.92)
        & df["longitude"].between(-74.26, -73.70)
    )

    valid_res = df["resolution_hours"].dropna()
    positive_res = valid_res[valid_res >= 0]

    desc_series = df["descriptor"].fillna("").astype(str)
    desc_word_counts = desc_series.apply(lambda x: len(x.split()))

    audit = {
        "rows": int(len(df)),
        "columns": int(df.shape[1] - 3),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_unique_keys": int(df["unique_key"].duplicated().sum()),
        "date_range": {
            "min_created": str(df["created_date_dt"].min()),
            "max_created": str(df["created_date_dt"].max()),
        },
        "valid_coordinates_count": int(valid_coords.sum()),
        "valid_nyc_bbox_count": int(nyc_bbox.sum()),
        "resolved_with_closed_date": int(valid_res.shape[0]),
        "negative_resolution_hours_count": int((valid_res < 0).sum()),
        "positive_resolution_hours_stats": {
            "count": int(positive_res.shape[0]),
            "mean": round(float(positive_res.mean()), 2),
            "median": round(float(positive_res.median()), 2),
            "p90": round(float(np.percentile(positive_res, 90)), 2),
            "p99": round(float(np.percentile(positive_res, 99)), 2),
            "max": round(float(positive_res.max()), 2),
        },
        "descriptor_word_count_stats": {
            "non_empty_pct": round(float((desc_series.str.len() > 0).mean() * 100), 2),
            "mean_words": round(float(desc_word_counts.mean()), 2),
            "median_words": round(float(desc_word_counts.median()), 2),
            "max_words": int(desc_word_counts.max()),
        },
        "unique_complaint_types": int(df["complaint_type"].nunique()),
        "unique_agencies": int(df["agency"].nunique()),
        "top_20_complaint_types": top_complaints,
        "top_15_agencies": top_agencies,
        "borough_distribution": borough_counts,
        "status_distribution": status_counts,
        "missing_summary": missing_summary,
    }

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_json = EVAL_DIR / "dataset_audit.json"
    out_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Audit written to {out_json}")
    print(f"Rows: {audit['rows']:,}, Unique complaint_types: {audit['unique_complaint_types']}, Unique agencies: {audit['unique_agencies']}")
    print(f"Valid NYC bbox coords: {audit['valid_nyc_bbox_count']:,} ({audit['valid_nyc_bbox_count']/audit['rows']*100:.1f}%)")
    print(f"Resolved (>=0h): {audit['positive_resolution_hours_stats']['count']:,}, Negative duration: {audit['negative_resolution_hours_count']:,}")
    print(f"Median resolution hours: {audit['positive_resolution_hours_stats']['median']}h, Mean: {audit['positive_resolution_hours_stats']['mean']}h")
    print(f"Descriptor non-empty: {audit['descriptor_word_count_stats']['non_empty_pct']}%, Mean words: {audit['descriptor_word_count_stats']['mean_words']}")
    return audit


if __name__ == "__main__":
    run_audit()
