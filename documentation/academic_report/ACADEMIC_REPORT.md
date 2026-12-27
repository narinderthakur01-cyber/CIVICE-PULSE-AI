# CIVICPULSE AI: INTELLIGENT PUBLIC GRIEVANCE & URBAN PROBLEM ANALYTICS

---

## 1. COVER PAGE
- **Title:** CivicPulse AI — Intelligent Public Grievance & Urban Problem Analytics
- **Degree:** Bachelor of Technology (B.Tech) in Computer Science & Engineering (8th Semester Major Project)
- **Submitted By:** `[Student Name]` (`[University Roll Number]`)
- **Under the Supervision of:** `[Supervisor Name]`, `[Designation]`
- **Department:** Department of Computer Science & Engineering
- **Institution:** `[University / Institute Name]`
- **Academic Year:** 2026–2027

---

## 2. CERTIFICATE
This is to certify that the major project report entitled **"CivicPulse AI — Intelligent Public Grievance & Urban Problem Analytics"** is a bonafide record of independent research and software engineering work carried out by **`[Student Name]`** (`[Roll Number]`) under my supervision in partial fulfillment of the requirements for the award of the degree of Bachelor of Technology in Computer Science & Engineering at `[University / Institute Name]`.

- **Supervisor Signature:** ____________________  
- **Head of Department:** ____________________  
- **External Examiner:** ____________________  

---

## 3. DECLARATION
I hereby declare that the project work presented in this report is original and has been carried out independently using verifiable public open data (NYC 311 Service Requests, ODbL) and approved open-source libraries. All experimental metrics reported herein originate directly from executed training runs and held-out evaluations without fabrication.

- **Date:** `[Submission Date]`  
- **Place:** `[City]`  
- **Signature:** `[Student Name]`

---

## 4. ACKNOWLEDGEMENT
I express my sincere gratitude to `[Supervisor Name]` for guidance, constructive technical reviews, and encouragement throughout this eighth-semester project. I also thank `[Head of Department Name]` and the faculty of `[Department Name]` for providing the academic environment, and the City of New York Open Data team for publishing the NYC 311 Service Requests dataset under the Open Database License (ODbL).

---

## 5. ABSTRACT
Urban municipal governance relies on timely intake, accurate routing, and spatial prioritization of citizen grievances. Traditional grievance portals operate as passive record-keeping forms, resulting in manual triage bottlenecks, inconsistent department assignment, and reactive resource allocation. **CivicPulse AI** is an end-to-end Data Science and Machine Learning decision-support platform designed as an eighth-semester B.Tech CSE academic prototype. Built upon 75,000 real-world NYC 311 Service Requests (`erm2-nwe9`) stratified across all 12 months of 2024, the system integrates leakage-free preprocessing, Supervised Machine Learning (5 classifiers and 5 regressors), Natural Language Processing (NLTK normalization, lemmatization, Bag of Words, TF-IDF N-grams, and keyword extraction), Unsupervised Learning (K-Means, Haversine DBSCAN, Isolation Forest anomaly detection, and PCA), and TensorFlow/Keras Deep Learning (Feedforward ANN and Neural Text Classifier). A normalized PostgreSQL database with Argon2id authentication and role-based access control (`CITIZEN`, `ADMIN`) powers a multipage Streamlit application featuring a Citizen Portal, Municipal Administration Console, Urban Intelligence Dashboard, AI Prediction Laboratory, Model Performance Laboratory, and Dataset Explorer. On a 20% held-out stratified test set (15,000 records), Tuned Logistic Regression achieved `99.78%` accuracy (`0.9949` Macro F1), matching the Keras Feedforward ANN (`99.78%` accuracy, `0.9947` Macro F1) while offering faster CPU inference. On a temporal 80/20 split with `log1p` target transformation, Random Forest Regressor achieved the lowest error (`45.28` hours MAE, `0.2905` R²). Spatial clustering identified `k=4` macro-clusters (Silhouette `0.4657`) and `36` dense Haversine hotspots, while Isolation Forest flagged `4` anomalous borough-day profiles for investigation.

---

## 6. TABLE OF CONTENTS
1. Cover Page | 2. Certificate | 3. Declaration | 4. Acknowledgement | 5. Abstract | 6. Table of Contents | 7. List of Figures | 8. List of Tables | 9. Introduction | 10. Problem Statement | 11. Project Objectives | 12. Literature Review | 13. Existing System | 14. Proposed System | 15. Feasibility Study | 16. Dataset Description | 17. Exploratory Data Analysis | 18. Feature Engineering | 19. System Architecture | 20. Database Design | 21. Supervised ML Methodology | 22. Unsupervised ML Methodology | 23. NLP Methodology | 24. Deep Learning Methodology | 25. Mathematical Intuition | 26. Application Implementation | 27. Results and Discussion | 28. Model Evaluation | 29. Testing | 30. Application Screenshots | 31. Deployment | 32. Limitations | 33. Future Scope | 34. Conclusion | 35. References.

---

## 7. LIST OF FIGURES
*(Mapped directly to `documentation/evidence_manifest.csv`, all saved at 300 DPI)*
- **Figure 17.1:** `01_complaint_category_distribution.png` — Top 12 Complaint Categories + Other
- **Figure 16.1:** `02_missing_values_summary.png` — Missing Value Percentage by Column
- **Figure 17.2:** `03_resolution_duration_distribution.png` — Raw vs. `log1p` Resolution Duration
- **Figure 17.3:** `04_monthly_seasonal_trends.png` — Monthly & Seasonal Complaint Trends (2024)
- **Figure 17.4:** `05_borough_and_agency_performance.png` — Borough Volume & Agency Median Resolution
- **Figure 17.5:** `06_correlation_heatmap.png` — Numerical Feature Correlation Matrix
- **Figure 27.1:** `01_classification_confusion_matrix.png` — Tuned Logistic Regression Confusion Matrix
- **Figure 28.1:** `02_classification_model_comparison.png` — 5-Classifier Comparison
- **Figure 28.2:** `03_regression_residuals_and_fit.png` — Regression Residuals & Actual vs. Predicted
- **Figure 28.3:** `04_regression_model_comparison.png` — 5-Regressor MAE/RMSE Comparison
- **Figure 22.1:** `01_kmeans_elbow_and_silhouette.png` — K-Means Elbow & Silhouette Curves
- **Figure 22.2:** `02_spatial_hotspot_clusters.png` — K-Means vs. Haversine DBSCAN Hotspots
- **Figure 22.3:** `03_pca_and_anomaly_detection.png` — 2D PCA & Isolation Forest Anomaly Signals
- **Figure 23.1:** `01_nlp_model_comparison.png` — BoW vs. TF-IDF N-gram Benchmark
- **Figure 24.1:** `01_ann_training_curves.png` — Keras Feedforward ANN Loss & Accuracy Curves
- **Figure 24.2:** `02_neural_text_training_curves.png` — Neural Text Classifier Training Curves
- **Figure 28.4:** `03_ml_vs_dl_comparison.png` — Traditional ML vs. Deep Learning Comparison

---

## 8. LIST OF TABLES
- **Table 16.1:** Dataset Feasibility Matrix
- **Table 16.2:** NYC 311 Data Dictionary (16 Columns)
- **Table 20.1:** Normalized PostgreSQL Schema Summary (7 Tables)
- **Table 27.1:** Supervised Classification Results (15,000 Held-Out Samples)
- **Table 27.2:** Resolution Duration Regression Results (Temporal Test Set)
- **Table 27.3:** NLP Text-Only Classification Benchmark
- **Table 27.4:** Deep Learning vs. Traditional ML Summary
- **Table 29.1:** Pytest Automated Verification Results

---

## 9. INTRODUCTION
Modern cities generate vast streams of citizen-reported service requests covering housing heating failures, illegal parking, street potholes, sanitation, water leaks, and public noise. Analyzing these grievances systematically enables municipal planners to route issues to the right department, estimate resolution timelines, and detect emerging neighborhood hotspots before problems escalate. **CivicPulse AI** demonstrates how classical Machine Learning, Natural Language Processing, Unsupervised Clustering, Deep Learning, and relational database engineering can be unified into an explainable urban decision-support web application.

## 10. PROBLEM STATEMENT
Existing civic grievance portals suffer from four operational gaps: (1) citizens must manually guess technical complaint categories and departments, causing misrouting; (2) no data-driven resolution duration estimate is provided at intake; (3) geographical hotspots and sudden complaint spikes are not automatically surfaced to administrators; and (4) historical records and live operational queues are rarely integrated into a unified analytical interface.

## 11. PROJECT OBJECTIVES
1. Acquire and audit a verifiable real-world municipal grievance dataset (75,000 NYC 311 records).
2. Build a leakage-free preprocessing and feature engineering pipeline using Scikit-learn `ColumnTransformer`.
3. Train, tune, and compare 5 supervised classification algorithms and 5 regression algorithms.
4. Implement transparent rule-based priority estimation (admin-overridable).
5. Detect spatial hotspots (K-Means, DBSCAN) and temporal/borough anomalies (Isolation Forest, PCA).
6. Benchmark NLTK + BoW/TF-IDF N-gram pipelines and extract registration-time keywords.
7. Train and evaluate TensorFlow/Keras Deep Learning models against traditional ML on CPU.
8. Architect a normalized PostgreSQL database with Argon2id authentication and strict RBAC.
9. Deliver a multipage Streamlit application and verify end-to-end quality with `pytest`.

## 12. LITERATURE REVIEW
- **311 Municipal Analytics:** Offenhuber (2015) and Kontokosta et al. (2017) analyzed NYC 311 data to study urban service equity and reporting bias, highlighting that complaint density reflects both infrastructure issues and civic reporting propensity.
- **Short-Text Grievance Classification:** Joachims (1998) and Manning et al. (2008) established that TF-IDF with linear classifiers (Logistic Regression, Linear SVM) provides strong baselines on high-dimensional sparse text representations.
- **Spatial Hotspot Detection:** Ester et al. (1996) introduced DBSCAN for density-based spatial clustering capable of discovering arbitrary-shaped urban clusters while isolating spatial noise.
- **Anomaly Detection:** Liu et al. (2008) proposed Isolation Forest for linear-time anomaly detection via random feature partitioning.

## 13. EXISTING SYSTEM
Conventional grievance portals provide static web forms backed by basic CRUD databases. Routing is manual, priority is unassigned or arbitrary, and reporting is limited to static monthly spreadsheets without predictive modeling or spatial clustering.

## 14. PROPOSED SYSTEM
CivicPulse AI integrates offline-trained ML/DL/NLP pipelines (`models/*.joblib`, `models/*.keras`) with a PostgreSQL-backed Streamlit application. At registration, the system predicts complaint category, confidence, suggested department, estimated resolution hours, extracted keywords, and rule-based priority, while persisting all records and audit trails in PostgreSQL.

## 15. FEASIBILITY STUDY
- **Technical Feasibility:** Python 3.13.3, Scikit-learn 1.8, TensorFlow 2.20 (CPU), Streamlit 1.56, and PostgreSQL 18 run comfortably within 16 GB RAM without requiring a dedicated GPU.
- **Economic Feasibility:** Built 100% on open-source software and ODbL open data; deployable on free tiers of Streamlit Community Cloud and Neon PostgreSQL.
- **Operational Feasibility:** Role-based portals separate citizen self-service from municipal triage, with transparent explanations and human override controls.

## 16. DATASET DESCRIPTION
Detailed in [DATASET_AUDIT.md](file:///c:/Users/narin/OneDrive/Attachments/Desktop/CivicsSense-AI/DATASET_AUDIT.md): 75,000 real-world NYC 311 records (`erm2-nwe9`, ODbL) sampled at 6,250 rows/month across all 12 months of 2024. Zero duplicates, `98.3%` valid NYC bounding-box coordinates, `73,516` valid non-negative resolved records (median `9.47h`, mean `357.19h`), `162` raw complaint types (grouped into Top 12 + `Other`), and `15` agencies.

## 17. EXPLORATORY DATA ANALYSIS
Executed via [run_phase2_eda.py](file:///c:/Users/narin/OneDrive/Attachments/Desktop/CivicsSense-AI/scripts/run_phase2_eda.py). Key findings:
- **Class Imbalance:** `Illegal Parking` (`11,424`), `Noise - Residential` (`6,382`), and `HEAT/HOT WATER` (`5,161`) dominate the top categories.
- **Skewness:** Resolution hours are strongly right-skewed (median `9.47h` vs. 99th percentile `7,650.53h`), motivating `log1p` target transformation.
- **Borough & Agency Variance:** Brooklyn (`23,910`) and Queens (`18,192`) lead volume; `NYPD` (`31,346`) and `HPD` (`15,864`) handle the majority of requests with distinct median turnaround times.

## 18. FEATURE ENGINEERING
Implemented in [pipeline.py](file:///c:/Users/narin/OneDrive/Attachments/Desktop/CivicsSense-AI/src/preprocessing/pipeline.py). Extracts strictly registration-time features: `created_hour`, `day_of_week`, `month`, `season`, `is_weekend`, `desc_char_len`, `desc_word_count`, and `combined_text` (`descriptor | location_type`). Excludes `closed_date`, `status`, `resolution_description`, and `agency` to eliminate data leakage.

## 19. SYSTEM ARCHITECTURE
Documented in [ARCHITECTURE_DIAGRAMS.md](file:///c:/Users/narin/OneDrive/Attachments/Desktop/CivicsSense-AI/documentation/diagrams/ARCHITECTURE_DIAGRAMS.md) with 8 Mermaid diagrams (System Architecture, DFD Level 0 & 1, ER Diagram, ML Pipeline, Complaint Lifecycle, Use Case, and Deployment Architecture).

## 20. DATABASE DESIGN
Implemented in [models.py](file:///c:/Users/narin/OneDrive/Attachments/Desktop/CivicsSense-AI/src/database/models.py) with 7 normalized SQLAlchemy tables: `users`, `departments`, `complaints`, `complaint_status_history`, `model_predictions`, `model_metadata`, and `historical_grievances`, with foreign keys, unique constraints, and composite indexes.

## 21. SUPERVISED ML METHODOLOGY
Implemented in [train_supervised.py](file:///c:/Users/narin/OneDrive/Attachments/Desktop/CivicsSense-AI/src/machine_learning/train_supervised.py). Compares 5 classifiers on an 80/20 stratified split + 3-fold `StratifiedKFold` `RandomizedSearchCV`, and 5 regressors on an 80/20 temporal split using `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` on resolved records `<= 720h`.

## 22. UNSUPERVISED ML METHODOLOGY
Implemented in [train_unsupervised.py](file:///c:/Users/narin/OneDrive/Attachments/Desktop/CivicsSense-AI/src/clustering/train_unsupervised.py). K-Means (`k=2..10`), Haversine DBSCAN (`eps=0.5km, min_samples=25`), Isolation Forest (`contamination=0.05` on daily borough profiles), and 2D PCA.

## 23. NLP METHODOLOGY
Implemented in [text_pipeline.py](file:///c:/Users/narin/OneDrive/Attachments/Desktop/CivicsSense-AI/src/nlp/text_pipeline.py). Regex cleaning, NLTK `word_tokenize`, stopword filtering, `WordNetLemmatizer`, Bag of Words vs. TF-IDF (Unigram & Bigram) comparison, and TF-IDF keyword extraction.

## 24. DEEP LEARNING METHODOLOGY
Implemented in [train_dl.py](file:///c:/Users/narin/OneDrive/Attachments/Desktop/CivicsSense-AI/src/deep_learning/train_dl.py). Feedforward ANN (`128 -> Dropout(0.3) -> 64 -> Dropout(0.2) -> 13 Softmax`) and Neural Text Classifier (`TextVectorization -> Embedding(32) -> GlobalAveragePooling1D -> Dense(64) -> Softmax`) trained with Adam (`1e-3`), `sparse_categorical_crossentropy`, and per-model `EarlyStopping(patience=3)`.

## 25. MATHEMATICAL INTUITION
- **TF-IDF:** $\text{TF-IDF}(t, d) = (1 + \log \text{tf}_{t,d}) \cdot \log \frac{N}{1 + \text{df}_t}$
- **Softmax & Cross-Entropy:** $P(y=c|x) = \frac{e^{z_c}}{\sum_j e^{z_j}}$, $\mathcal{L} = -\log P(y_{\text{true}}|x)$
- **Log-Target Regression:** Modeling $\tilde{y} = \ln(1 + y)$ stabilizes variance across right-skewed resolution durations and guarantees $\hat{y} = \max(0, e^{\hat{\tilde{y}}} - 1) \ge 0$.
- **Haversine Distance:** $d = 2R \arcsin\sqrt{\sin^2(\Delta\phi/2) + \cos\phi_1\cos\phi_2\sin^2(\Delta\lambda/2)}$

## 26. APPLICATION IMPLEMENTATION
Multipage Streamlit app (`app.py` + 6 pages in `pages/`) using `@st.cache_resource` for model singletons, `@st.cache_data` for Parquet/JSON caching, PyDeck for spatial maps, Plotly for interactive charts, and Argon2id + SQLAlchemy RBAC.

## 27. RESULTS AND DISCUSSION & 28. MODEL EVALUATION
*(All figures from executed JSON evaluation files)*
- **Classification (15,000 test rows):**
  - Logistic Regression (Baseline): Acc `0.9915`, Macro F1 `0.9836`
  - Multinomial Naive Bayes: Acc `0.9934`, Macro F1 `0.9866`
  - Decision Tree: Acc `0.9955`, Macro F1 `0.9903`
  - Random Forest: Acc `0.9971`, Macro F1 `0.9934`
  - Linear SVM: Acc `0.9973`, Macro F1 `0.9938`
  - **Logistic Regression (Tuned):** Acc `0.9978`, Macro F1 `0.9949`, Weighted F1 `0.9978` *(Selected)*
- **Regression (Temporal test set, `<= 720h`):**
  - Linear Regression: MAE `46.17h`, RMSE `100.48h`, R² `0.2866`
  - Ridge Regression: MAE `46.21h`, RMSE `100.62h`, R² `0.2845`
  - Decision Tree Regressor: MAE `47.74h`, RMSE `104.73h`, R² `0.2249`
  - **Random Forest Regressor:** MAE `45.28h`, RMSE `100.20h`, R² `0.2905` *(Selected)*
  - Gradient Boosting Regressor: MAE `45.71h`, RMSE `103.71h`, R² `0.2399`
- **NLP Benchmark:** TF-IDF (1–2 N-gram) + Logistic Regression achieved `0.9975` accuracy (`0.9944` Macro F1).
- **Unsupervised:** K-Means `k=4` (Silhouette `0.4657`); DBSCAN `36` clusters (`26.38%` noise); Isolation Forest `4/72` anomalies; PCA `81.62%` 2D variance.
- **Deep Learning:** Feedforward ANN achieved `0.9978` accuracy (`0.9947` Macro F1), matching Tuned Logistic Regression, while the Neural Text Classifier (`Embedding + GlobalAveragePooling1D`) achieved `0.9972` accuracy (`0.9930` Macro F1).

## 29. TESTING
Detailed in [TEST_REPORT.md](file:///c:/Users/narin/OneDrive/Attachments/Desktop/CivicsSense-AI/TEST_REPORT.md): `pytest -v` executed `5` test suites covering preprocessing, anti-leakage, NLP, priority rules, saved-model inference, Argon2id auth, RBAC, and DB persistence — **5 passed in 34.49s**.

## 30. APPLICATION SCREENSHOTS
Tracked in `documentation/evidence_manifest.csv` and `documentation/screenshots/`. *(Live Streamlit UI screenshot checklist included for final PostgreSQL-connected capture).*

## 31. DEPLOYMENT
Documented in [DEPLOYMENT_GUIDE.md](file:///c:/Users/narin/OneDrive/Attachments/Desktop/CivicsSense-AI/DEPLOYMENT_GUIDE.md) for local Windows + PostgreSQL 18 and cloud Streamlit Community Cloud + Neon PostgreSQL.

## 32. LIMITATIONS & 33. FUTURE SCOPE
Documented in [KNOWN_LIMITATIONS.md](file:///c:/Users/narin/OneDrive/Attachments/Desktop/CivicsSense-AI/KNOWN_LIMITATIONS.md). Future scope includes multilingual NLP, active learning from admin category corrections, and real-time municipal SLA integration.

## 34. CONCLUSION
CivicPulse AI fulfills all objectives of an end-to-end, reproducible, and academically defensible urban grievance analytics platform, demonstrating that well-engineered linear TF-IDF models can match deep neural networks on structured short-text civic data while remaining fast and explainable on CPU.

## 35. REFERENCES
1. City of New York Open Data. *311 Service Requests from 2010 to Present (`erm2-nwe9`)*. ODbL. https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2010-to-Present/erm2-nwe9
2. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, 2825–2830.
3. Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). *A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise (DBSCAN)*. KDD.
4. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). *Isolation Forest*. IEEE ICDM.
5. Bird, S., Klein, E., & Loper, E. (2009). *Natural Language Processing with Python*. O'Reilly Media.
6. Abadi, M., et al. (2016). *TensorFlow: A System for Large-Scale Machine Learning*. OSDI.
7. Kontokosta, C. E., Hong, B., & Korsberg, K. (2017). *Equity in 311 Reporting: Understanding Socio-Spatial Differentials in the Propensity to Complain*. Bloomberg Data for Good Exchange.
