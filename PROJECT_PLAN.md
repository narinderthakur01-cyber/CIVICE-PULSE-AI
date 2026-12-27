# CivicPulse AI — Project Plan

**Project Title:** CivicPulse AI — Intelligent Public Grievance & Urban Problem Analytics  
**Academic Context:** 8th Semester B.Tech Computer Science & Engineering Major Project  
**Status:** Active Development (Academic Prototype — Not affiliated with any government agency)

## Phase Roadmap

1. **Environment & Documentation Setup:** Python 3.13.3 `.venv`, approved stack verification, directory structure, Git initialization, reproducible random seed (`42`).
2. **Phase 1 — Dataset Research & Selection:** Evaluate public municipal grievance datasets (e.g., NYC 311 Open Data API / Socrata), verify schema, license, size (50,000–100,000 records), text availability, coordinates, timestamps, and departments. Produce audit report, data dictionary, and acquisition script.
3. **Phase 2 — Data Preprocessing & EDA:** Cleaning, missing value & duplicate handling, timestamp parsing, leakage-free feature engineering, `ColumnTransformer` + `Pipeline`, 300 DPI EDA visualizations with interpretations.
4. **Phase 3 — Supervised Machine Learning:** Complaint category classification (Logistic Regression, Multinomial NB, Decision Tree, Random Forest, Linear SVM), resolution duration regression (Linear, Ridge, Decision Tree, Random Forest, Gradient Boosting), rule-based/ML priority estimation, CV & hyperparameter tuning, Joblib export.
5. **Phase 4 — Unsupervised Machine Learning:** K-Means (Elbow + Silhouette), DBSCAN spatial hotspot detection, Isolation Forest anomaly detection, PCA analysis.
6. **Phase 5 — Natural Language Processing:** NLTK normalization, tokenization, lemmatization, BoW, TF-IDF, N-grams, keyword extraction, text classification comparison, reusable inference pipeline.
7. **Phase 6 — Deep Learning:** TensorFlow/Keras Feedforward ANN and Neural Text Classifier (TextVectorization + Embedding + LSTM/Dense), training curves, CPU optimization, comparison against traditional ML.
8. **Phase 7 — Database & Authentication:** PostgreSQL + SQLAlchemy normalized schema (Users, Departments, Complaints, Status History, Model Predictions, Model Metadata, Historical Records), Argon2id password hashing, RBAC (`CITIZEN`, `ADMIN`), initialization & migration scripts.
9. **Phase 8 — Streamlit Application:** Multipage editorial municipal intelligence UI (Public Landing, Citizen Portal, Municipal Admin, Urban Intelligence Dashboard, AI Prediction Lab, Model Performance Lab, Dataset Explorer).
10. **Phase 9 — Testing & QA:** Pytest suite for preprocessing, inference, DB, auth, analytics, leakage checks; end-to-end verification and browser screenshots.
11. **Phase 10 — Deployment & Academic Package:** Streamlit Community Cloud + Neon PostgreSQL guide, 70–80 page academic report content, 15–20 slide deck content, 40+ viva Q&As, live demo script.
