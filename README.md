# CivicPulse AI — Intelligent Public Grievance & Urban Problem Analytics

> **Academic Prototype Notice:** Eighth-semester B.Tech Computer Science & Engineering major project. Built on public NYC 311 Open Data (`erm2-nwe9`, ODbL) for academic research and decision-support demonstration. Not affiliated with any government agency.

## Key Features
- **Citizen Portal:** Register/login (Argon2id), submit grievances, receive real-time ML category suggestions, TF-IDF keywords, department routing, rule-based priority, and estimated resolution duration, and track status timelines (`PENDING` → `ASSIGNED` → `IN_PROGRESS` → `RESOLVED` / `REJECTED`).
- **Municipal Administration Console:** Role-based triage queue (`ADMIN` only), search/filter, department assignment, priority override, resolution remarks, and CSV export.
- **Urban Intelligence Dashboard:** Interactive PyDeck heatmaps & K-Means spatial cluster maps, monthly/seasonal trends, agency performance, and Isolation Forest anomaly signals.
- **AI & Model Performance Laboratories:** Live CPU inference testing and transparent experimental comparisons across Supervised ML (5 classifiers, 5 regressors), NLP (BoW vs. TF-IDF N-grams), Unsupervised ML (K-Means, DBSCAN, PCA, Isolation Forest), and Deep Learning (Keras Feedforward ANN & Neural Text Classifier).
- **Dataset Explorer:** Searchable historical dataset preview, data dictionary, missingness audit, and 300 DPI EDA figures.

## Quick Start
See [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) for local Windows setup, PostgreSQL initialization, and Streamlit Community Cloud + Neon deployment instructions.
