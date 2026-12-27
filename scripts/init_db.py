"""
Phase 7: Database Initialization & Idempotent Seeding Script for CivicPulse AI.

Creates all PostgreSQL tables, seeds municipal departments, creates the
administrator and safe demonstration citizen accounts, loads model metadata,
and imports a clean sample of historical NYC 311 records for analytics.
"""

import json
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (  # noqa: E402
    DEFAULT_ADMIN_EMAIL,
    DEFAULT_ADMIN_PASSWORD,
    EVAL_DIR,
    PROCESSED_DATA_DIR,
)
from src.authentication.auth import hash_password, register_citizen  # noqa: E402
from src.database.connection import create_db_engine, get_db_session  # noqa: E402
from src.database.models import (  # noqa: E402
    Base,
    Department,
    HistoricalGrievance,
    ModelMetadata,
    User,
)
from src.database.repository import create_complaint  # noqa: E402

DEPARTMENTS = [
    ("NYPD", "New York City Police Department", "Parking, noise, blocked driveways, and public safety."),
    ("HPD", "Department of Housing Preservation & Development", "Heat/hot water, plumbing, unsanitary conditions, and housing."),
    ("DSNY", "Department of Sanitation", "Dirty conditions, illegal dumping, and waste collection."),
    ("DOT", "Department of Transportation", "Street conditions, potholes, traffic signals, and street lights."),
    ("DEP", "Department of Environmental Protection", "Water system, water leaks, sewer, and noise."),
    ("DOB", "Department of Buildings", "Construction, structural safety, and building permits."),
    ("DOHMH", "Department of Health & Mental Hygiene", "Public health, food safety, and pest control."),
    ("DPR", "Department of Parks & Recreation", "Parks, trees, and public recreational spaces."),
    ("DHS", "Department of Homeless Services", "Homeless person assistance and outreach."),
    ("TLC", "Taxi & Limousine Commission", "For-hire vehicle and taxi complaints."),
]


def ensure_database_exists(db_url: str) -> None:
    """Create the target PostgreSQL database if it does not already exist."""
    url_obj = make_url(db_url)
    if not url_obj.drivername.startswith("postgresql"):
        return
    target_db = url_obj.database
    if not target_db:
        return
    maint_url = url_obj.set(database="postgres")
    maint_engine = create_engine(maint_url, isolation_level="AUTOCOMMIT")
    try:
        with maint_engine.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": target_db},
            ).scalar()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{target_db}"'))
                print(f"Created PostgreSQL database '{target_db}'.")
            else:
                print(f"PostgreSQL database '{target_db}' already exists.")
    finally:
        maint_engine.dispose()


def init_database(db_url: str = None, historical_limit: int = 5000) -> None:
    from src.database.connection import get_database_url
    resolved_url = db_url or get_database_url()
    ensure_database_exists(resolved_url)
    engine = create_db_engine(resolved_url)
    Base.metadata.create_all(bind=engine)
    print("Database tables verified/created.")

    with get_db_session(db_url) as session:
        # 1. Seed Departments
        for code, name, desc in DEPARTMENTS:
            if not session.query(Department).filter(Department.code == code).first():
                session.add(Department(code=code, name=name, description=desc))
        session.flush()

        # 2. Seed Administrator account securely
        admin_email = DEFAULT_ADMIN_EMAIL.strip().lower()
        if not session.query(User).filter(User.email == admin_email).first():
            session.add(
                User(
                    full_name="Municipal Administrator",
                    email=admin_email,
                    password_hash=hash_password(DEFAULT_ADMIN_PASSWORD),
                    role="ADMIN",
                )
            )

        # 3. Seed safe demonstration Citizen account & sample demo complaint
        demo_email = "citizen.demo@civicpulse.local"
        demo_user = session.query(User).filter(User.email == demo_email).first()
        if not demo_user:
            demo_user = register_citizen(
                session,
                full_name="Demo Citizen",
                email=demo_email,
                password="CitizenDemo!2026",
            )
            create_complaint(
                session,
                citizen=demo_user,
                title="No heat in apartment building",
                description="No heat and no hot water in residential building since morning.",
                borough="BROOKLYN",
                location_type="Residential Building",
                street_address="120 Flatbush Ave",
                latitude=40.6885,
                longitude=-73.9806,
                citizen_selected_category="HEAT/HOT WATER",
                predicted_category="HEAT/HOT WATER",
                prediction_confidence=0.92,
                predicted_duration_hours=36.0,
                suggested_priority="HIGH",
                suggested_department_code="HPD",
                extracted_keywords="heat, hot water, residential",
                is_demo=True,
            )

        # 4. Seed Model Metadata from evaluation JSONs if available
        sup_path = EVAL_DIR / "supervised_ml_results.json"
        if sup_path.exists():
            sup = json.loads(sup_path.read_text(encoding="utf-8"))
            best_clf = next(
                (m for m in sup["classification"]["models"] if m["model"] == sup["classification"]["best_model"]),
                None,
            )
            if best_clf and not session.query(ModelMetadata).filter(ModelMetadata.model_name == best_clf["model"]).first():
                session.add(ModelMetadata(
                    model_name=best_clf["model"],
                    task_type="Classification",
                    framework="Scikit-learn",
                    artifact_path="models/category_classifier.joblib",
                    metric_name="weighted_f1",
                    metric_value=float(best_clf["f1_weighted"]),
                ))
            best_reg = next(
                (m for m in sup["regression"]["models"] if m["model"] == sup["regression"]["best_model"]),
                None,
            )
            if best_reg and not session.query(ModelMetadata).filter(ModelMetadata.model_name == best_reg["model"]).first():
                session.add(ModelMetadata(
                    model_name=best_reg["model"],
                    task_type="Regression",
                    framework="Scikit-learn",
                    artifact_path="models/duration_regressor.joblib",
                    metric_name="mae_hours",
                    metric_value=float(best_reg["mae_hours"]),
                ))

        # 5. Seed Historical Grievance sample if empty
        hist_count = session.query(HistoricalGrievance).count()
        parquet_path = PROCESSED_DATA_DIR / "nyc_311_cleaned.parquet"
        if hist_count == 0 and parquet_path.exists():
            df = pd.read_parquet(parquet_path).head(historical_limit)
            records = []
            for _, r in df.iterrows():
                records.append(
                    HistoricalGrievance(
                        unique_key=str(r["unique_key"]),
                        created_date=pd.to_datetime(r["created_date"]).to_pydatetime(),
                        closed_date=pd.to_datetime(r["closed_date"]).to_pydatetime() if pd.notna(r["closed_date"]) else None,
                        agency=str(r["agency"]),
                        complaint_type=str(r["complaint_type"]),
                        target_category=str(r["target_category"]),
                        descriptor=str(r["descriptor"])[:255] if pd.notna(r["descriptor"]) else None,
                        location_type=str(r["location_type"])[:120] if pd.notna(r["location_type"]) else None,
                        borough=str(r["borough"]),
                        latitude=float(r["latitude"]) if pd.notna(r["latitude"]) else None,
                        longitude=float(r["longitude"]) if pd.notna(r["longitude"]) else None,
                        status=str(r["status"]),
                        resolution_hours=float(r["resolution_hours"]) if pd.notna(r["resolution_hours"]) else None,
                    )
                )
            session.bulk_save_objects(records)
            print(f"Seeded {len(records):,} historical grievance records into database.")

    print("Database initialization complete.")


if __name__ == "__main__":
    init_database()
