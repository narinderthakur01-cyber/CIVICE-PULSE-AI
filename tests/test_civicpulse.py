"""
Phase 9: Automated QA & Verification Test Suite for CivicPulse AI.
Covers preprocessing, anti-leakage, NLP, saved-model inference,
priority rules, Argon2id authentication, RBAC authorization, and DB persistence.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.authentication.auth import authenticate_user, register_citizen, verify_password  # noqa: E402
from src.database.connection import create_db_engine, get_db_session  # noqa: E402
from src.database.models import Base, Department, User  # noqa: E402
from src.database.repository import (  # noqa: E402
    admin_update_complaint,
    create_complaint,
    get_complaint_by_tracking_id,
    get_complaints_for_user,
)
from src.inference.predictor import CivicPulsePredictor  # noqa: E402
from src.inference.priority_rules import estimate_priority  # noqa: E402
from src.nlp.text_pipeline import preprocess_text  # noqa: E402
from src.preprocessing.pipeline import (  # noqa: E402
    clean_raw_grievances,
    engineer_registration_features,
)


def test_preprocessing_and_leakage_guards():
    raw = pd.DataFrame([
        {
            "unique_key": 1,
            "created_date": "2024-06-01T10:00:00",
            "closed_date": "2024-06-02T10:00:00",
            "agency": "hpd",
            "complaint_type": "HEAT/HOT WATER",
            "descriptor": "ENTIRE BUILDING",
            "location_type": "Residential Building",
            "borough": "brooklyn",
            "latitude": 40.68,
            "longitude": -73.95,
            "status": "Closed",
        },
        {
            "unique_key": 2,
            "created_date": "2024-06-05T10:00:00",
            "closed_date": "2024-06-04T10:00:00",  # Negative duration anomaly
            "agency": "nypd",
            "complaint_type": "Illegal Parking",
            "descriptor": "Blocked Hydrant",
            "location_type": "Street/Sidewalk",
            "borough": "queens",
            "latitude": 99.0,  # Invalid coordinate outside NYC
            "longitude": -73.8,
            "status": "Closed",
        },
    ])
    cleaned = clean_raw_grievances(raw)
    assert cleaned.loc[0, "resolution_hours"] == pytest.approx(24.0)
    assert pd.isna(cleaned.loc[1, "resolution_hours"])
    assert pd.isna(cleaned.loc[1, "latitude"])
    assert cleaned.loc[0, "borough"] == "BROOKLYN"

    feat = engineer_registration_features(cleaned)
    assert "created_hour" in feat.columns
    assert "season" in feat.columns
    assert feat.loc[0, "season"] == "Summer"
    assert feat.loc[0, "desc_word_count"] == 2


def test_nlp_preprocessing():
    processed = preprocess_text("Broken Streetlights & Potholes near 5th Ave!")
    assert "broken" in processed
    assert "streetlight" in processed
    assert "pothole" in processed
    assert "&" not in processed


def test_priority_rules():
    high = estimate_priority("HEAT/HOT WATER", "No heat and urgent leak in building")
    assert high.priority == "HIGH"
    assert "Rule-Based" in high.method

    low = estimate_priority("Other", "General inquiry")
    assert low.priority == "LOW"


def test_saved_model_inference():
    predictor = CivicPulsePredictor()
    if not predictor.is_ready():
        pytest.skip("Model artifacts not yet trained.")

    res = predictor.predict(
        title="No heat in apartment",
        description="No heat or hot water in residential building",
        borough="BRONX",
        location_type="Residential Building",
    )
    assert res["predicted_category"]
    assert res["predicted_duration_hours"] >= 0.0
    assert res["suggested_agency"]
    assert res["priority"] in {"HIGH", "MEDIUM", "LOW"}

    with pytest.raises(ValueError):
        predictor.predict(title="  ", description="  ")


def test_database_auth_rbac_and_persistence(tmp_path):
    db_file = tmp_path / "test_civicpulse.db"
    db_url = f"sqlite:///{db_file}"
    engine = create_db_engine(db_url)
    Base.metadata.create_all(bind=engine)

    with get_db_session(db_url) as session:
        session.add(Department(code="HPD", name="Housing Preservation"))
        session.add(Department(code="NYPD", name="Police Department"))
        from src.authentication.auth import hash_password
        admin = User(
            full_name="Admin User",
            email="admin@test.local",
            password_hash=hash_password("AdminPass!123"),
            role="ADMIN",
        )
        session.add(admin)

        c1 = register_citizen(session, "Alice Citizen", "alice@test.local", "AlicePass!123")
        c2 = register_citizen(session, "Bob Citizen", "bob@test.local", "BobPass!123")
        assert c1.role == "CITIZEN"
        assert verify_password("AlicePass!123", c1.password_hash)

        comp = create_complaint(
            session=session,
            citizen=c1,
            title="Broken streetlight",
            description="Streetlight out at main intersection for 3 nights.",
            borough="BROOKLYN",
            predicted_category="Street Condition",
            prediction_confidence=0.85,
            predicted_duration_hours=18.5,
            suggested_priority="MEDIUM",
            suggested_department_code="NYPD",
        )
        tid = comp.tracking_id

    # New session: verify persistence & RBAC
    with get_db_session(db_url) as session:
        alice = authenticate_user(session, "alice@test.local", "AlicePass!123")
        bob = authenticate_user(session, "bob@test.local", "BobPass!123")
        admin = authenticate_user(session, "admin@test.local", "AdminPass!123")
        assert alice is not None and bob is not None and admin is not None

        # Bob cannot see Alice's complaint in list or by tracking ID
        assert len(get_complaints_for_user(session, bob)) == 0
        with pytest.raises(PermissionError):
            get_complaint_by_tracking_id(session, bob, tid)

        # Alice can see her own complaint, but cannot perform admin update
        alice_list = get_complaints_for_user(session, alice)
        assert len(alice_list) == 1
        with pytest.raises(PermissionError):
            admin_update_complaint(
                session, alice, alice_list[0].id, "RESOLVED", "LOW", "HPD", "Hack"
            )

        # Admin can view and resolve Alice's complaint
        admin_list = get_complaints_for_user(session, admin)
        assert len(admin_list) == 1
        updated = admin_update_complaint(
            session, admin, admin_list[0].id, "RESOLVED", "HIGH", "HPD", "Crew dispatched"
        )
        assert updated.status == "RESOLVED"
        assert updated.final_priority == "HIGH"


def test_db_url_special_char_password_encoding(monkeypatch):
    from config.settings import build_database_url
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("PG_HOST", "localhost")
    monkeypatch.setenv("PG_PORT", "5432")
    monkeypatch.setenv("PG_USER", "postgres")
    monkeypatch.setenv("PG_PASSWORD", "p@ss:w#rd/1")
    monkeypatch.setenv("PG_DB", "civicpulse_db")
    url = build_database_url()
    assert "p%40ss%3Aw%23rd%2F1" in url
    assert url.endswith("/civicpulse_db")
