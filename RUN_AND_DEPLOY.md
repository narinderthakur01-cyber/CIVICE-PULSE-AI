# CivicPulse AI — Run, Publish & Deploy Guide

This guide covers running **CivicPulse AI** locally from a fresh clone, initializing PostgreSQL, verifying the application, publishing to GitHub manually, and deploying to **Streamlit Community Cloud** with a hosted **Neon PostgreSQL** database.

---

## 1. Prerequisites & Supported Environment

- **Python:** `3.11+` (developed and verified on Python `3.13.3`)
- **Database:** PostgreSQL `15+` (verified locally with PostgreSQL `18`, or Neon PostgreSQL for cloud)
- **Git:** For cloning and manual GitHub publishing

---

## 2. Local Setup (Fresh Clone)

### Step 1 — Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux (bash/zsh):**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 2 — Download Required NLTK Corpora

The NLP preprocessing pipeline (`src/nlp/text_pipeline.py`) uses NLTK tokenizers, stopwords, and WordNet lemmatization:

```powershell
python -c "import nltk; [nltk.download(p, quiet=True) for p in ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']]"
```

### Step 3 — Configure Environment Variables (`.env`)

Copy `.env.example` to `.env` and fill in your local PostgreSQL credentials and strong secrets:

```powershell
Copy-Item .env.example .env
```

Required variables in `.env`:
- `PG_HOST` (default: `localhost`)
- `PG_PORT` (default: `5432`)
- `PG_USER` (default: `postgres`)
- `PG_PASSWORD` — set your local PostgreSQL password (special characters are URL-encoded automatically by `config/settings.py`)
- `PG_DB` (default: `civicpulse_db`)
- `DATABASE_URL` — leave empty to use `PG_*`, or set a full SQLAlchemy URL (overrides `PG_*`)
- `APP_SECRET_KEY` — replace with a random 32+ character string
- `DEFAULT_ADMIN_EMAIL` — administrator login email (default: `admin@civicpulse.local`)
- `DEFAULT_ADMIN_PASSWORD` — **replace before publishing/deploying**

> **Security:** Never commit `.env` or `.streamlit/secrets.toml`. Both are listed in `.gitignore`.

---

## 3. Model Artifacts & Datasets

### Pre-Trained Models (Included in Repository)
The `models/` directory is tracked in Git and includes all inference artifacts required by the app:
- `models/category_classifier.joblib` — complaint category classifier
- `models/duration_regressor.joblib` — resolution duration regressor
- `models/nlp_text_classifier.joblib` — TF-IDF NLP classifier (used for keyword extraction)
- `models/kmeans_hotspots.joblib` — K-Means spatial hotspot model
- `models/anomaly_detector.joblib` — Isolation Forest anomaly detector
- `models/category_agency_map.json` — category-to-department mapping
- `models/ann_classifier.keras`, `models/ann_preprocessor.joblib`, `models/label_encoder.joblib`, `models/neural_text_classifier.keras` — deep learning evaluation artifacts

### Historical NYC 311 Dataset (Not Committed — Reproducible)
Because `data/raw/nyc_311_raw.csv` (~29 MB) and `data/processed/nyc_311_cleaned.parquet` (~4.4 MB) are excluded via `.gitignore`, generate them locally when needed:

```powershell
python scripts/acquire_dataset.py
python scripts/run_phase2_eda.py
```

- `scripts/acquire_dataset.py` downloads 75,000 stratified 2024 records from the NYC Open Data SODA API (`erm2-nwe9`) to `data/raw/nyc_311_raw.csv`.
- `scripts/run_phase2_eda.py` creates `data/processed/nyc_311_cleaned.parquet` and regenerates the EDA plots in `documentation/screenshots/eda/`.

### Optional: Retrain Models Locally
If you want to rebuild the model artifacts and evaluation JSONs from `nyc_311_cleaned.parquet`:
```powershell
python src/machine_learning/train_supervised.py
python src/clustering/train_unsupervised.py
python src/nlp/text_pipeline.py
python src/deep_learning/train_dl.py
```

---

## 4. Database Initialization & Seeded Accounts

Ensure your PostgreSQL server is running, then initialize the schema and seed data:

```powershell
python scripts/init_db.py
```

What `scripts/init_db.py` does (idempotently):
1. Creates the target database (if it does not exist).
2. Creates all 7 ORM tables (`users`, `departments`, `complaints`, `complaint_status_history`, `model_predictions`, `model_metadata`, `historical_grievances`).
3. Seeds 10 municipal departments (`NYPD`, `HPD`, `DSNY`, `DOT`, `DEP`, `DOB`, `DOHMH`, `DPR`, `DHS`, `TLC`).
4. Creates the Administrator account from `DEFAULT_ADMIN_EMAIL` and `DEFAULT_ADMIN_PASSWORD`.
5. Creates a sample Citizen demonstration account (`citizen.demo@civicpulse.local` / `CitizenDemo!2026`) with 1 sample complaint marked `is_demo=True`.
6. Imports up to 5,000 historical NYC 311 records into `historical_grievances` if `data/processed/nyc_311_cleaned.parquet` is present.

### Replacing Seeded Credentials Before Publishing
1. **Administrator:** Set a custom `DEFAULT_ADMIN_EMAIL` and strong `DEFAULT_ADMIN_PASSWORD` in `.env` or deployment secrets **before** running `scripts/init_db.py`. If already created, update or deactivate the old admin row in `users`.
2. **Citizen Demo Account:** `scripts/init_db.py` seeds `citizen.demo@civicpulse.local` / `CitizenDemo!2026` for public demonstration. For a private or production-like instance, disable or delete that user (`UPDATE users SET is_active = false WHERE email = 'citizen.demo@civicpulse.local';`).
3. **Citizen Self-Registration:** New citizen accounts can be created directly on the **Citizen Registration** tab of `app.py` (strictly enforced as `CITIZEN` role).

---

## 5. Running Tests & Launching Locally

### Run Automated Tests
```powershell
pytest -v
```
Tests run against a temporary SQLite database (`tmp_path`), so they do not modify your PostgreSQL database.

### Launch the Streamlit App
- **Entry point:** `app.py`
- **Command:**
  ```powershell
  streamlit run app.py
  ```
- Open the printed local URL (default: `http://localhost:8501`).

### Smoke-Check Checklist
1. **Home (`app.py`):** Verify title, subtitle, quick links (**Submit or Track a Complaint**, **Explore Historical Data**), Sign In, and **About & Project Credits**.
2. **Citizen Portal (`pages/1_Citizen_Portal.py`):** Sign in as a citizen, click **Analyze with CivicPulse AI**, submit a test complaint, confirm a `CP-XXXXXXXX` tracking ID is generated, and inspect **My Complaint History** and **Track by ID**.
3. **Municipal Admin (`pages/2_Municipal_Admin.py`):** Sign in with the `ADMIN` account, verify KPIs load, filter complaints, and update a test complaint's status/department/remarks. (Verify a `CITIZEN` account receives `Access Denied`.)
4. **Urban Intelligence (`pages/3_Urban_Intelligence.py`):** Verify geospatial map, monthly/seasonal trends, and Isolation Forest anomalies load (from `nyc_311_cleaned.parquet` locally, or from PostgreSQL `historical_grievances` if parquet is absent).
5. **AI Prediction Lab (`pages/4_AI_Prediction_Lab.py`):** Run live inference and confirm category, confidence, duration estimate, and NLP keywords render.
6. **Model Performance Lab (`pages/5_Model_Performance_Lab.py`) & Dataset Explorer (`pages/6_Dataset_Explorer.py`):** Verify evaluation tables, 300 DPI plots, and searchable dataset preview load.

---

## 6. Troubleshooting Common Issues

| Symptom | Likely Cause | Fix |
| --- | --- | --- |
| `Database connection error` on Sign In | PostgreSQL not running, wrong `.env` password, or missing `DATABASE_URL` secret | Start PostgreSQL service; verify `.env` or `.streamlit/secrets.toml`; run `python scripts/init_db.py`. |
| `FATAL: password authentication failed` | Incorrect `PG_PASSWORD` or stale process env | Update `PG_PASSWORD` in `.env` and restart Streamlit. |
| `Trained model artifacts were not found in models/` | Missing `.joblib` files in `models/` | Verify `models/` contains `category_classifier.joblib`, `duration_regressor.joblib`, `nlp_text_classifier.joblib`. |
| `Historical NYC 311 data is not available yet` | `data/processed/nyc_311_cleaned.parquet` missing and `historical_grievances` empty | Run `python scripts/acquire_dataset.py` and `python scripts/run_phase2_eda.py`, then `python scripts/init_db.py`. |
| `NLTK LookupError` | NLTK corpora not downloaded | Run the Step 2 NLTK download command with internet access. |
| `Port 8501 is already in use` | Another Streamlit instance is running | Stop the existing process or run `streamlit run app.py --server.port 8502`. |

---

## 7. Manual GitHub Publishing Steps

Target repository: `https://github.com/narinderthakur01-cyber/CIVICE-PULSE-AI`  
Suggested GitHub topics: `streamlit`, `postgresql`, `machine-learning`, `nlp`, `nyc-311`, `civic-tech`

1. Sign in to your active GitHub account and confirm that you own or have write access to `https://github.com/narinderthakur01-cyber/CIVICE-PULSE-AI`. For a new repository receiving existing local history, create it empty (no README, `.gitignore`, or license initialized on GitHub).
2. Review and commit only the intended application files (do not stage `.env`, `.venv/`, `data/raw/*.csv`, `data/processed/*.parquet`, or local report exports). Inspect `git status` and the staged diff before committing:
   ```powershell
   git status
   git diff --cached --stat
   ```
3. If `origin` is absent, the target repository is empty, and no separate local `main` branch exists, run:
   ```powershell
   git remote add origin https://github.com/narinderthakur01-cyber/CIVICE-PULSE-AI.git
   git branch -M main
   git remote -v
   git push -u origin main
   ```
4. If `origin` already points to the correct repository, skip `git remote add`. If it points elsewhere, a separate local `main` branch exists, or the remote already contains commits, inspect the state (`git remote -v`, `git branch -a`, `git fetch origin`) and merge/preserve both histories before pushing. Never force-push or bypass a GitHub rejection or secret warning.

---

## 8. Deployment Guide: Streamlit Community Cloud + Neon PostgreSQL

**Platform Choice:** **Streamlit Community Cloud** with **Neon PostgreSQL** (serverless external PostgreSQL).  
Streamlit Community Cloud natively runs `app.py` with `requirements.txt`, supports Python `3.11`–`3.13`, loads the committed `models/` artifacts (~7.3 MB total), and connects to Neon over SSL.

### Step 1 — Create a Separate Demo Database on Neon
1. Create a Neon project and a dedicated **demo** database (e.g., `civicpulse_demo`) separate from any local or private data.
2. Copy the SQLAlchemy-compatible connection string:
   ```text
   postgresql+psycopg2://<USER>:<PASSWORD>@<HOST>/<DB_NAME>?sslmode=require
   ```

### Step 2 — Initialize the Hosted Demo Database (From Your Machine)
Before launching on Streamlit Cloud, run `scripts/init_db.py` once against the Neon database using a temporary environment variable (so `historical_grievances` is also seeded with up to 5,000 public NYC 311 rows from your local `nyc_311_cleaned.parquet`):

```powershell
$env:DATABASE_URL="postgresql+psycopg2://<USER>:<PASSWORD>@<HOST>/<DB_NAME>?sslmode=require"
$env:DEFAULT_ADMIN_EMAIL="admin@yourdomain.example"
$env:DEFAULT_ADMIN_PASSWORD="your-strong-admin-password"
python scripts/init_db.py
```

### Step 3 — Configure Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io) and select **New app**.
2. **Repository:** `narinderthakur01-cyber/CIVICE-PULSE-AI`
3. **Branch:** `main`
4. **Main file path:** `app.py`
5. **Advanced settings → Python version:** `3.11` or `3.12` (or `3.13`).
6. **Advanced settings → Secrets:** Paste the following (replacing placeholders):
   ```toml
   DATABASE_URL = "postgresql+psycopg2://<USER>:<PASSWORD>@<HOST>/<DB_NAME>?sslmode=require"
   APP_SECRET_KEY = "<RANDOM_32_CHAR_SECRET>"
   DEFAULT_ADMIN_EMAIL = "<ADMIN_EMAIL>"
   DEFAULT_ADMIN_PASSWORD = "<STRONG_ADMIN_PASSWORD>"
   ```
7. Click **Deploy**.

### Step 4 — Post-Deployment Verification
Once the build finishes and the public URL loads:
1. Open the public URL and verify the **CivicPulse AI** landing page renders cleanly.
2. Sign in with the demo citizen account or register a new citizen account.
3. Submit a test complaint in **Citizen Portal** and verify AI prediction + `CP-XXXXXXXX` tracking ID persistence.
4. Sign in as the configured `ADMIN` user in **Municipal Admin** and verify triage updates persist.
5. Open **Urban Intelligence**, **AI Prediction Lab**, **Model Performance Lab**, and **Dataset Explorer** to confirm all pages render without errors.
