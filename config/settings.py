"""
Centralized configuration and reproducibility constants for CivicPulse AI.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))

DATA_DIR = PROJECT_ROOT / os.getenv("DATA_DIR", "data")
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / os.getenv("MODELS_DIR", "models")
DOCS_DIR = PROJECT_ROOT / "documentation"
EVAL_DIR = DOCS_DIR / "evaluation_results"
SCREENSHOTS_DIR = DOCS_DIR / "screenshots"
DIAGRAMS_DIR = DOCS_DIR / "diagrams"

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://postgres:postgres@localhost:5432/civicpulse_db",
)
APP_SECRET_KEY = os.getenv("APP_SECRET_KEY", "dev-only-secret-key-change-in-prod")
DEFAULT_ADMIN_EMAIL = os.getenv("DEFAULT_ADMIN_EMAIL", "admin@civicpulse.local")
DEFAULT_ADMIN_PASSWORD = os.getenv("DEFAULT_ADMIN_PASSWORD", "ChangeMeAdmin!2026")
