"""
Reusable Inference Pipeline for CivicPulse AI.
Loads saved Joblib / Keras artifacts once and performs CPU-fast predictions
for complaint category, resolution duration, department routing,
TF-IDF keywords, and rule-based priority estimation.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import MODELS_DIR  # noqa: E402
from src.inference.priority_rules import PriorityAssessment, estimate_priority  # noqa: E402
from src.nlp.text_pipeline import extract_top_keywords, preprocess_text  # noqa: E402
from src.preprocessing.pipeline import SEASON_MAP  # noqa: E402

BOROUGH_DEFAULT_COORDS: Dict[str, Tuple[float, float]] = {
    "MANHATTAN": (40.7831, -73.9712),
    "BROOKLYN": (40.6782, -73.9442),
    "QUEENS": (40.7282, -73.7949),
    "BRONX": (40.8448, -73.8648),
    "STATEN ISLAND": (40.5795, -74.1502),
    "Unspecified": (40.7128, -74.0060),
}


class CivicPulsePredictor:
    """Thread-safe, read-only inference wrapper around saved CivicPulse AI models."""

    def __init__(self, models_dir: Path = MODELS_DIR):
        self.models_dir = models_dir
        self.clf = self._load_joblib("category_classifier.joblib")
        self.reg = self._load_joblib("duration_regressor.joblib")
        self.nlp_clf = self._load_joblib("nlp_text_classifier.joblib")
        self.cat_agency_map = self._load_json("category_agency_map.json") or {}

    def _load_joblib(self, filename: str) -> Any:
        path = self.models_dir / filename
        if not path.exists():
            return None
        return joblib.load(path)

    def _load_json(self, filename: str) -> Any:
        path = self.models_dir / filename
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def is_ready(self) -> bool:
        return self.clf is not None and self.reg is not None

    def predict(
        self,
        title: str,
        description: str,
        borough: str = "BROOKLYN",
        location_type: str = "Street/Sidewalk",
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        hour: int = 12,
        day_of_week: int = 2,
        month: int = 6,
    ) -> Dict[str, Any]:
        """Run full registration-time inference from saved models."""
        if not self.is_ready():
            raise RuntimeError(
                "Trained model artifacts not found in models/. Run Phase 3 training first."
            )

        clean_desc = f"{title.strip()} {description.strip()}".strip()
        if not clean_desc:
            raise ValueError("Complaint title or description cannot be empty.")

        b_upper = (borough or "Unspecified").strip().upper()
        if b_upper not in BOROUGH_DEFAULT_COORDS:
            b_upper = "Unspecified"
        default_lat, default_lon = BOROUGH_DEFAULT_COORDS[b_upper]
        lat = float(latitude) if latitude is not None else default_lat
        lon = float(longitude) if longitude is not None else default_lon

        combined_text = f"{clean_desc} | {location_type or 'Unspecified'}"
        season = SEASON_MAP.get(month, "Summer")
        is_weekend = 1 if day_of_week >= 5 else 0

        row_df = pd.DataFrame([{
            "combined_text": combined_text,
            "latitude": lat,
            "longitude": lon,
            "created_hour": int(hour),
            "day_of_week": int(day_of_week),
            "month": int(month),
            "is_weekend": int(is_weekend),
            "desc_char_len": len(clean_desc),
            "desc_word_count": len(clean_desc.split()),
            "borough": b_upper,
            "season": season,
            "location_type": location_type or "Unspecified",
        }])

        predicted_category = str(self.clf.predict(row_df)[0])
        confidence: Optional[float] = None
        top_probabilities: List[Tuple[str, float]] = []
        if hasattr(self.clf, "predict_proba"):
            probs = self.clf.predict_proba(row_df)[0]
            classes = self.clf.classes_
            order = np.argsort(probs)[::-1]
            confidence = round(float(probs[order[0]]), 4)
            top_probabilities = [
                (str(classes[i]), round(float(probs[i]), 4))
                for i in order[:3]
            ]

        row_df["target_category"] = predicted_category
        raw_dur = float(self.reg.predict(row_df)[0])
        predicted_duration_hours = round(max(0.5, raw_dur), 2)

        suggested_agency = self.cat_agency_map.get(predicted_category, "NYPD")

        keywords: List[Tuple[str, float]] = []
        if self.nlp_clf is not None and "vec" in self.nlp_clf.named_steps:
            keywords = extract_top_keywords(
                combined_text, self.nlp_clf.named_steps["vec"], top_k=5
            )

        priority_obj: PriorityAssessment = estimate_priority(
            category=predicted_category,
            description=clean_desc,
            location_type=location_type,
        )

        return {
            "predicted_category": predicted_category,
            "confidence": confidence,
            "top_probabilities": top_probabilities,
            "predicted_duration_hours": predicted_duration_hours,
            "suggested_agency": suggested_agency,
            "keywords": keywords,
            "processed_text": preprocess_text(combined_text),
            "priority": priority_obj.priority,
            "priority_reasons": priority_obj.reasons,
            "priority_method": priority_obj.method,
        }
