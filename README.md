# CivicPulse AI

**Public Grievance Management and Urban Analytics**

> **Repository:** https://github.com/narinderthakur01-cyber/CIVICE-PULSE-AI  
> **Suggested Topics:** `streamlit`, `postgresql`, `machine-learning`, `nlp`, `nyc-311`, `civic-tech`

CivicPulse AI is an academic prototype for public grievance intake, AI-assisted routing and resolution estimation, role-based complaint tracking, and historical NYC 311 urban analytics. It is not affiliated with New York City 311 or any official government agency.

For complete local setup, database initialization, manual GitHub publishing, and Streamlit Community Cloud deployment instructions, see **[RUN_AND_DEPLOY.md](RUN_AND_DEPLOY.md)**.

---

## Verified Features

1. **Public Landing & Authentication (`app.py`):**
   - Citizen self-registration (strictly enforced `CITIZEN` role) and Argon2id-hashed sign-in.
   - Direct navigation to **Submit or Track a Complaint** and **Explore Historical Data**.
2. **Citizen Grievance Portal (`pages/1_Citizen_Portal.py`):**
   - Submit public infrastructure complaints with AI-assisted category, department routing, priority assessment, TF-IDF keyword extraction, and statistical resolution duration estimates.
   - Category override before submission, unique `CP-XXXXXXXX` tracking ID generation, complaint history table (with sample/demo record labeling), and status timeline lookup.
3. **Municipal Administration Console (`pages/2_Municipal_Admin.py`):**
   - Role-restricted (`ADMIN` only) triage queue with live KPIs, status/borough/text filtering, department assignment, priority overrides, status lifecycle updates (`PENDING` → `ASSIGNED` → `IN_PROGRESS` → `RESOLVED` / `REJECTED`), and CSV export.
4. **Urban Intelligence Dashboard (`pages/3_Urban_Intelligence.py`):**
   - Interactive geospatial heatmap and K-Means spatial cluster map, monthly and seasonal trends, agency median resolution times, and Isolation Forest borough-day anomaly signals.
5. **AI Prediction & Model Performance Labs (`pages/4_AI_Prediction_Lab.py`, `pages/5_Model_Performance_Lab.py`):**
   - Live CPU inference testing with saved Scikit-learn and NLTK pipelines, plus held-out evaluation metrics and 300 DPI plots across Supervised ML, NLP, Unsupervised ML, and Keras Deep Learning.
6. **Dataset Explorer (`pages/6_Dataset_Explorer.py`):**
   - Searchable preview of historical NYC 311 records, missingness/data dictionary summary, and EDA figures.

---

## Data Attribution & Known Scope

- **Primary Historical Dataset:** NYC 311 Service Requests (`erm2-nwe9`), 2024 full-year monthly stratified sample (75,000 records, 6,250/month) via [NYC Open Data](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2010-to-Present/erm2-nwe9), licensed under the **Open Data Commons Open Database License (ODbL)**.
- **Predictions & Estimates:** Category, agency, priority, and resolution-hour outputs are statistical estimates from historical 2024 NYC 311 records, not guaranteed service-level deadlines.
- **Database Support:** PostgreSQL (via `PG_*` environment variables or `DATABASE_URL` / Streamlit secrets).

---

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -c "import nltk; [nltk.download(p, quiet=True) for p in ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']]"
Copy-Item .env.example .env
# Edit .env with your PostgreSQL password and admin credentials
python scripts/init_db.py
pytest -v
streamlit run app.py
```

See **[RUN_AND_DEPLOY.md](RUN_AND_DEPLOY.md)** for full dataset acquisition, troubleshooting, and cloud deployment instructions.

---

## Project Credits

- **Project author:** Narinder Thakur
- **Programme:** B.Tech Computer Science and Engineering
- **Mentor:** Tushar Sir
- **Institute:** Falcon Technologies, Mohali
- **University:** Rayat Bahra University, Mohali
