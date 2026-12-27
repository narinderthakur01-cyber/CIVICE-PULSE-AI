"""
Centralized configuration and reproducibility constants for CivicPulse AI.
Supports either a full DATABASE_URL or structured PG_* variables
(which safely handle special characters in passwords via URL.create).
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy.engine import URL

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))

DATA_DIR = PROJECT_ROOT / os.getenv("DATA_DIR", "data")
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / os.getenv("MODELS_DIR", "models")
DOCS_DIR = PROJECT_ROOT / "documentation"
EVAL_DIR = DOCS_DIR / "evaluation_results"
SCREENSHOTS_DIR = DOCS_DIR / "screenshots"
DIAGRAMS_DIR = DOCS_DIR / "diagrams"


def build_database_url() -> str:
    """Resolve DATABASE_URL from env or safely construct it from PG_* variables."""
    explicit_url = os.getenv("DATABASE_URL", "").strip()
    if explicit_url:
        return explicit_url

    pg_user = os.getenv("PG_USER", "postgres").strip()
    pg_password = os.getenv("PG_PASSWORD", "postgres")
    pg_host = os.getenv("PG_HOST", "localhost").strip()
    pg_port = int(os.getenv("PG_PORT", "5432"))
    pg_db = os.getenv("PG_DB", "civicpulse_db").strip()

    return URL.create(
        drivername="postgresql+psycopg2",
        username=pg_user,
        password=pg_password,
        host=pg_host,
        port=pg_port,
        database=pg_db,
    ).render_as_string(hide_password=False)


DATABASE_URL = build_database_url()
APP_SECRET_KEY = os.getenv("APP_SECRET_KEY", "dev-only-secret-key-change-in-prod")
DEFAULT_ADMIN_EMAIL = os.getenv("DEFAULT_ADMIN_EMAIL", "admin@civicpulse.local")
DEFAULT_ADMIN_PASSWORD = os.getenv("DEFAULT_ADMIN_PASSWORD", "ChangeMeAdmin!2026")
