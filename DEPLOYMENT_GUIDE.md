# CivicPulse AI — Deployment Guide

## 1. Deployment Architecture
- **Source Control:** GitHub
- **Application Hosting:** Streamlit Community Cloud
- **Cloud Database:** Neon PostgreSQL (`postgresql+psycopg2://...?sslmode=require`)
- **Local Development Database:** PostgreSQL 18

> **Note:** Do not deploy the Streamlit server as a Vercel serverless function; Streamlit requires a persistent WebSocket server (Streamlit Community Cloud).

---

## 2. Local Windows Setup

```powershell
# 1. Create and activate virtual environment
python -m venv .venv --system-site-packages
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
Copy-Item .env.example .env
# Edit .env with your PostgreSQL DATABASE_URL and APP_SECRET_KEY

# 4. Acquire dataset, run preprocessing, and train models (if artifacts not present)
python scripts\acquire_dataset.py
python scripts\run_phase2_eda.py
python src\machine_learning\train_supervised.py
python src\clustering\train_unsupervised.py
python src\nlp\text_pipeline.py
python src\deep_learning\train_dl.py

# 5. Initialize PostgreSQL tables, departments, and demo accounts
python scripts\init_db.py

# 6. Run automated tests
pytest -v

# 7. Launch Streamlit application
streamlit run app.py
```

---

## 3. Cloud Deployment (Neon PostgreSQL + Streamlit Community Cloud)

### Step A — Provision Neon PostgreSQL
1. Create a free project at [neon.tech](https://neon.tech).
2. Copy the connection string (SQLAlchemy format):
   `postgresql+psycopg2://<user>:<password>@<endpoint>.neon.tech/<dbname>?sslmode=require`
3. Run `scripts/init_db.py` once from your local machine with `DATABASE_URL` pointing to Neon so all tables, departments, admin user, and historical sample records are created.

### Step B — Deploy on Streamlit Community Cloud
1. Push the repository to GitHub (ensure `.env`, `.streamlit/secrets.toml`, and `data/raw/*.csv` are NOT committed; `.gitignore` already excludes them).
2. In Streamlit Community Cloud, click **New app**, select your GitHub repository, branch (`main`), and main file `app.py`.
3. Under **Advanced settings → Secrets**, paste:
   ```toml
   DATABASE_URL = "postgresql+psycopg2://USER:PASSWORD@HOST/DBNAME?sslmode=require"
   APP_SECRET_KEY = "your-long-random-secret"
   DEFAULT_ADMIN_EMAIL = "admin@civicpulse.local"
   DEFAULT_ADMIN_PASSWORD = "YourStrongAdminPassword!2026"
   ```
4. Deploy and verify startup, login, citizen complaint submission, PostgreSQL persistence, and analytics pages.

---

## 4. Troubleshooting
- **Missing NLTK corpora on Cloud:** `.venv/nltk_data` is local; `src/nlp/text_pipeline.py` automatically falls back to `sklearn.feature_extraction.text.ENGLISH_STOP_WORDS` if NLTK corpora are absent, or you can add `nltk.txt` in the repo root.
- **Large Model Artifacts:** Scikit-learn models are saved with `compress=3` (`joblib.dump(..., compress=3)`) to stay well under GitHub's 100 MB file limit.
- **Database Connection Error:** Ensure `?sslmode=require` is included in the Neon PostgreSQL URI.
