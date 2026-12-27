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
- **Live PostgreSQL 18 Initialization (`scripts/init_db.py`):** Created `civicpulse_db`, verified all 7 tables (`users`: 2 initial + 1 E2E test citizen, `departments`: 10, `complaints`: 1 initial + `CP-8FB06528` E2E, `historical_grievances`: 5,000), and verified Argon2id authentication.
- **Live Streamlit Server (`http://localhost:8501`):** Cleared stale process (`PID 30800`), restarted cleanly on `http://localhost:8501`, and executed 9-step browser E2E verification covering Citizen Registration, Duplicate Registration Rejection, Invalid Password Rejection, Citizen Login, RBAC (`CITIZEN` denied on `Municipal Admin`), Complaint Registration (`CP-8FB06528`), Sign Out, Admin Login, and Admin Console Triage visibility.
