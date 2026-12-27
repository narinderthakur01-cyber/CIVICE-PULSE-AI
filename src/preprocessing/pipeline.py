"""
Phase 2: Reproducible Data Cleaning, Validation, and Feature Engineering
for CivicPulse AI (NYC 311 Service Requests).

Strict anti-leakage guarantee:
- Only registration-time attributes are exposed as model features.
- Post-submission fields (closed_date, status, resolution_description, agency)
  are excluded from registration-time feature matrices.
- All imputers, scalers, and encoders are constructed inside Scikit-learn
  ColumnTransformer / Pipeline objects and fitted only on training splits.
"""

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NYC_LAT_MIN, NYC_LAT_MAX = 40.47, 40.92
NYC_LON_MIN, NYC_LON_MAX = -74.26, -73.70

SEASON_MAP = {
    12: "Winter",
    1: "Winter",
    2: "Winter",
    3: "Spring",
    4: "Spring",
    5: "Spring",
    6: "Summer",
    7: "Summer",
    8: "Summer",
    9: "Autumn",
    10: "Autumn",
    11: "Autumn",
}

NUMERIC_FEATURES: List[str] = [
    "latitude",
    "longitude",
    "created_hour",
    "day_of_week",
    "month",
    "is_weekend",
    "desc_char_len",
    "desc_word_count",
]

CATEGORICAL_FEATURES: List[str] = [
    "borough",
    "location_type",
    "season",
]


def clean_raw_grievances(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw NYC 311 records, validate coordinates/timestamps, and remove duplicates."""
    cleaned = df.copy()

    # Drop exact duplicate rows or duplicate unique_keys
    cleaned = cleaned.drop_duplicates(subset=["unique_key"]).reset_index(drop=True)

    # Parse timestamps
    cleaned["created_date"] = pd.to_datetime(cleaned["created_date"], errors="coerce")
    cleaned["closed_date"] = pd.to_datetime(cleaned["closed_date"], errors="coerce")
    cleaned = cleaned.dropna(subset=["created_date", "complaint_type"]).reset_index(drop=True)

    # Standardize text fields
    cleaned["complaint_type"] = cleaned["complaint_type"].astype(str).str.strip()
    cleaned["descriptor"] = cleaned["descriptor"].fillna("Unspecified").astype(str).str.strip()
    cleaned["location_type"] = cleaned["location_type"].fillna("Unspecified").astype(str).str.strip()
    cleaned["borough"] = cleaned["borough"].fillna("Unspecified").astype(str).str.strip().str.upper()
    cleaned["agency"] = cleaned["agency"].fillna("UNKNOWN").astype(str).str.strip().str.upper()

    # Validate geographical coordinates within NYC bounding box
    valid_coords = (
        cleaned["latitude"].between(NYC_LAT_MIN, NYC_LAT_MAX)
        & cleaned["longitude"].between(NYC_LON_MIN, NYC_LON_MAX)
    )
    cleaned.loc[~valid_coords, ["latitude", "longitude"]] = np.nan

    # Compute resolution duration in hours for resolved records
    duration_hours = (
        cleaned["closed_date"] - cleaned["created_date"]
    ).dt.total_seconds() / 3600.0
    # Negative durations are data entry/clock anomalies; mark as NaN
    duration_hours = duration_hours.where(duration_hours >= 0, np.nan)
    cleaned["resolution_hours"] = duration_hours

    return cleaned


def engineer_registration_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create registration-time temporal, text-length, and combined-text features."""
    feat = df.copy()

    feat["created_hour"] = feat["created_date"].dt.hour
    feat["day_of_week"] = feat["created_date"].dt.dayofweek
    feat["month"] = feat["created_date"].dt.month
    feat["season"] = feat["month"].map(SEASON_MAP)
    feat["is_weekend"] = (feat["day_of_week"] >= 5).astype(int)

    desc_str = feat["descriptor"].fillna("").astype(str)
    feat["desc_char_len"] = desc_str.str.len()
    feat["desc_word_count"] = desc_str.apply(lambda s: len(s.split()))

    # Combined text input available at registration (descriptor + location context)
    feat["combined_text"] = (
        feat["descriptor"].fillna("Unspecified").astype(str)
        + " | "
        + feat["location_type"].fillna("Unspecified").astype(str)
    )
    return feat


def map_top_categories(
    series: pd.Series, top_n: int = 12, other_label: str = "Other"
) -> Tuple[pd.Series, List[str]]:
    """Keep the top_n most frequent complaint types and group the tail into other_label."""
    top_classes = series.value_counts().head(top_n).index.tolist()
    mapped = series.where(series.isin(top_classes), other_label)
    return mapped, top_classes


def build_tabular_preprocessor(
    numeric_cols: List[str] = None, categorical_cols: List[str] = None
) -> ColumnTransformer:
    """Build an unfitted Scikit-learn ColumnTransformer for tabular registration features."""
    num_cols = numeric_cols or NUMERIC_FEATURES
    cat_cols = categorical_cols or CATEGORICAL_FEATURES

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unspecified")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop",
    )
