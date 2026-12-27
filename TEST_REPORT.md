# CivicPulse AI — Test Report

**Test Framework:** `pytest 9.2.0` (Python 3.13.3)  
**Test Suite:** [test_civicpulse.py](file:///c:/Users/narin/OneDrive/Attachments/Desktop/CivicsSense-AI/tests/test_civicpulse.py)  
**Execution Date:** 2026-12-27  
**Outcome:** **5 passed in 34.49s** (`0` failed, `0` skipped)

## Executed Test Cases

| Test Case | Scope Verified | Result |
|---|---|---|
| `test_preprocessing_and_leakage_guards` | Negative duration filtering, NYC bounding box coordinate validation, borough standardization, registration-time feature engineering | PASSED |
| `test_nlp_preprocessing` | Lowercasing, punctuation removal, stopword filtering, WordNet lemmatization | PASSED |
| `test_priority_rules` | Transparent rule-based priority scoring (`HIGH`, `LOW`), non-ML attribution | PASSED |
| `test_saved_model_inference` | Loading saved Joblib pipelines, valid prediction outputs, non-negative duration, empty-input `ValueError` | PASSED |
| `test_database_auth_rbac_and_persistence` | Argon2id password hashing, Citizen-only public registration, cross-user tracking isolation (`PermissionError`), Citizen blocked from admin updates, Admin status/priority updates, cross-session DB persistence | PASSED |

## Additional Verification Notes
- End-to-end PostgreSQL 18 initialization (`scripts/init_db.py`) and live Streamlit UI screenshot capture require the local PostgreSQL password or Neon `DATABASE_URL` in `.env`.
