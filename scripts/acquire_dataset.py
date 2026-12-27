"""
Phase 1: Reproducible Dataset Acquisition Script for CivicPulse AI.

Fetches 75,000 real-world municipal grievance records from the official
NYC Open Data 311 Service Requests SODA API (dataset ID: erm2-nwe9)
by sampling 6,250 records from each of the 12 months of 2024 so that
monthly and seasonal trends are genuinely represented.
"""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import RAW_DATA_DIR  # noqa: E402

SOCRATA_CSV_URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.csv"
COLUMNS = [
    "unique_key",
    "created_date",
    "closed_date",
    "agency",
    "agency_name",
    "complaint_type",
    "descriptor",
    "location_type",
    "incident_zip",
    "incident_address",
    "street_name",
    "borough",
    "status",
    "resolution_description",
    "latitude",
    "longitude",
]
ROWS_PER_MONTH = 6_250
YEAR = 2024


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 checksum of a file."""
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()


def acquire_nyc_311(output_path: Path) -> pd.DataFrame:
    """Download reproducible monthly stratified batches from NYC Open Data SODA API."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    frames = []

    for month in range(1, 13):
        start_str = f"{YEAR}-{month:02d}-01T00:00:00"
        if month < 12:
            end_str = f"{YEAR}-{month + 1:02d}-01T00:00:00"
        else:
            end_str = f"{YEAR + 1}-01-01T00:00:00"

        where_clause = (
            f"created_date >= '{start_str}' AND created_date < '{end_str}'"
        )
        params = {
            "$select": ",".join(COLUMNS),
            "$where": where_clause,
            "$order": "created_date ASC",
            "$limit": ROWS_PER_MONTH,
        }
        batch_path = RAW_DATA_DIR / f"_batch_{month:02d}.csv"
        if not batch_path.exists():
            print(f"Fetching {ROWS_PER_MONTH} rows for {YEAR}-{month:02d}...")
            for attempt in range(1, 4):
                try:
                    resp = requests.get(SOCRATA_CSV_URL, params=params, timeout=90)
                    resp.raise_for_status()
                    batch_path.write_bytes(resp.content)
                    break
                except requests.RequestException as exc:
                    if attempt == 3:
                        raise
                    print(f"  Attempt {attempt} failed ({exc}); retrying...")
        else:
            print(f"Reusing cached batch for {YEAR}-{month:02d}...")

        df_batch = pd.read_csv(batch_path, low_memory=False)
        frames.append(df_batch)

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(output_path, index=False)
    for month in range(1, 13):
        (RAW_DATA_DIR / f"_batch_{month:02d}.csv").unlink(missing_ok=True)

    metadata = {
        "dataset_name": "NYC 311 Service Requests (2024 Full-Year Stratified Monthly Sample)",
        "source_portal": "NYC Open Data (Socrata)",
        "dataset_uid": "erm2-nwe9",
        "source_url": "https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2010-to-Present/erm2-nwe9",
        "api_endpoint": SOCRATA_CSV_URL,
        "license": "Open Data Commons Open Database License (ODbL)",
        "sampling_strategy": f"Stratified by month across all 12 months of {YEAR} ({ROWS_PER_MONTH} rows/month ordered by unique_key ASC)",
        "total_rows": int(len(df)),
        "total_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        "sha256": compute_sha256(output_path),
    }
    meta_path = RAW_DATA_DIR / "dataset_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {len(df):,} rows to {output_path}")
    print(f"Saved metadata to {meta_path}")
    return df


if __name__ == "__main__":
    out_file = RAW_DATA_DIR / "nyc_311_raw.csv"
    acquire_nyc_311(out_file)
