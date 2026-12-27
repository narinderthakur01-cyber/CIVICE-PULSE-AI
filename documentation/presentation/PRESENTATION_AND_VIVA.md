# CivicPulse AI — Presentation Deck (20 Slides), 42 Viva Q&As & Live Demo Script

---

## PART A: 20-SLIDE PRESENTATION OUTLINE

1. **Title Slide:** CivicPulse AI — Intelligent Public Grievance & Urban Problem Analytics | 8th Semester B.Tech CSE Major Project | `[Student Name]`, `[Roll Number]`, `[Supervisor Name]`.
2. **Problem Statement:** Urban municipal portals receive thousands of daily grievances; manual categorization, department routing, and hotspot identification cause triage delays and lack predictive visibility.
3. **Motivation:** Real-world 311 systems generate massive structured + short-text + geospatial logs that can power transparent decision support when combined with ML, NLP, and spatial clustering.
4. **Project Objectives:** Automate category suggestion, estimate resolution duration, route departments, detect spatial hotspots & anomalies, compare ML vs. DL, and provide Citizen & Admin portals backed by PostgreSQL.
5. **Existing System Limitations:** Static forms without AI triage, manual department routing, no resolution time estimation, and reactive rather than hotspot-driven planning.
6. **Proposed Solution (CivicPulse AI):** End-to-end Streamlit + PostgreSQL + Scikit-learn + NLTK + Keras platform with strict anti-leakage pipelines and RBAC.
7. **Dataset (NYC 311 `erm2-nwe9`):** 75,000 real-world records stratified across all 12 months of 2024 (6,250/month), ODbL license, 16 columns, 98.3% valid NYC coordinates, median resolution 9.47h.
8. **System Architecture:** Modular Python `src/` layers, saved Joblib/Keras artifacts, Argon2id auth, SQLAlchemy ORM, and multipage Streamlit UI.
9. **Data Preprocessing & EDA:** Coordinate bounding-box validation, negative duration filtering (31 anomalies removed), registration-time feature engineering, 300 DPI EDA visualizations.
10. **Supervised ML — Classification:** 5 algorithms compared on 20% stratified test set (`Logistic Regression (Tuned)`: `0.9978` Accuracy, `0.9949` Macro F1).
11. **Supervised ML — Regression & Priority:** Temporal 80/20 split with `log1p` target transform (`Random Forest Regressor`: `45.28h` MAE, `0.2905` R²); transparent rule-based priority heuristic.
12. **Unsupervised ML:** K-Means (`k=4`, Silhouette `0.4657`), DBSCAN Haversine (`eps=0.5km`, `36` clusters), Isolation Forest (`4` anomalous borough-day profiles), PCA (`81.62%` 2D variance).
13. **Natural Language Processing:** NLTK normalization, stopword removal, WordNet lemmatization; BoW vs. TF-IDF (1–2 N-gram) Logistic Regression (`0.9975` accuracy, `0.9944` Macro F1) + TF-IDF keyword extraction.
14. **Deep Learning:** Keras Feedforward ANN (`0.9978` accuracy, `0.9947` Macro F1) vs. Neural Text Classifier (`Embedding + GlobalAveragePooling1D`), with justification for not using LSTM on 2.31-word descriptors.
15. **Model Evaluation & Comparison:** Traditional ML (Tuned Logistic Regression `0.9978`) matches Feedforward ANN (`0.9978`) with faster CPU inference and higher interpretability.
16. **Citizen Portal:** Registration/login, AI pre-submission analysis, category override, tracking ID generation, and status timeline.
17. **Municipal Admin Dashboard:** KPI metrics, search/filter, department assignment, priority override, status lifecycle updates, CSV export.
18. **Urban Hotspot Analysis:** Interactive PyDeck heatmaps, K-Means spatial clusters, monthly/seasonal trends, and Isolation Forest anomaly flags.
19. **Limitations & Future Scope:** Survival bias in resolved-only regression, structured 311 descriptors vs. free-form prose, English-only NLP; future multilingual support and live municipal SLA integration.
20. **Conclusion:** Reproducible, leakage-free, database-backed academic prototype demonstrating practical urban intelligence.

---

## PART B: 42 VIVA QUESTIONS & ANSWERS

1. **Why did you choose NYC 311 (`erm2-nwe9`)?** — Real-world, ODbL-licensed municipal dataset with timestamps, categories, agencies, descriptors, and 98.3% valid coordinates; sampled 6,250 rows/month across all 12 months of 2024 (75,000 total).
2. **Why stratified monthly sampling instead of taking the first 75,000 rows?** — The first 75,000 rows only span 9 days of January 2024; monthly sampling captures all four seasons.
3. **What is data leakage and how did you prevent it?** — Using post-submission fields (`closed_date`, `status`, `resolution_description`, `agency`) at registration time would leak target information. We excluded them and fitted all `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, and `TfidfVectorizer` transformers strictly on training data.
4. **Why did you use a stratified split for classification and a temporal split for regression?** — Classification categories are relatively stationary across months, whereas resolution durations can drift over time; temporal splitting (first 80% chronological train, last 20% test) tests future generalization honestly.
5. **Why did you group `complaint_type` into Top 12 + `Other`?** — There are 162 unique types with a heavy long tail; grouping into 13 classes ensures sufficient support per class for reliable Macro F1 evaluation.
6. **Why did Tuned Logistic Regression beat or match complex models?** — Short structured descriptors (`2.31` words avg) combined with TF-IDF bigrams are nearly linearly separable in high-dimensional sparse space.
7. **Why is Macro F1 important alongside Accuracy?** — With class imbalance (`Illegal Parking` 11,424 vs. smaller classes), Accuracy can mask poor minority-class performance; Macro F1 weights every class equally.
8. **How did you handle right-skewed resolution durations?** — Median is 9.47h while mean is 357.19h. We capped extreme >720h backlog outliers, wrapped regressors in `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)`, and clipped predictions at `>= 0`.
9. **Why is regression R² around `0.29`?** — Actual municipal resolution depends on unmeasured variables (crew availability, weather, contractor backlog). An honest `0.29` R² reflects real-world operational variance without fabricating features.
10. **Why use rule-based priority instead of training an ML priority model?** — NYC 311 has no ground-truth priority label; inventing synthetic labels would violate academic integrity.
11. **What is the difference between `RandomizedSearchCV` and `GridSearchCV`?** — GridSearch tries every combination exhaustively; RandomizedSearch samples a fixed budget (`n_iter=8`) over distributions, saving CPU time while exploring wider ranges.
12. **Why did you use `StratifiedKFold` during CV?** — Preserves class proportions in each fold so minority classes are represented in both train and validation folds.
13. **How does K-Means choose `k`?** — Using the Elbow method (inertia) and Silhouette score (`k=4` achieved `0.4657`).
14. **Why use DBSCAN with Haversine distance?** — Euclidean distance on lat/lon degrees distorts north-south vs. east-west scale; Haversine computes true great-circle distance on Earth (`eps = 0.5 km / 6371.0` radians) and isolates spatial noise (`-1`).
15. **What does Isolation Forest detect in CivicPulse AI?** — Unusual borough-day profiles (volume, category diversity, resolution spikes) flagged as investigation signals, not confirmed emergencies.
16. **What is PCA doing in Phase 4?** — Projects 4 standardized borough-day features onto 2 orthogonal principal components capturing `81.62%` of total variance for visualization.
17. **What is the difference between Bag of Words and TF-IDF?** — BoW counts raw term occurrences; TF-IDF weights terms by frequency normalized by inverse document frequency, downweighting ubiquitous words.
18. **Why use N-grams `(1, 2)`?** — Captures two-word phrases like `"hot water"`, `"blocked driveway"`, and `"illegal parking"` that unigrams alone split apart.
19. **What is the difference between stemming and lemmatization?** — Stemming chops suffixes heuristically; WordNet lemmatization maps words to valid dictionary base forms (`"leaking"` → `"leak"`).
20. **How does keyword extraction work in the Citizen Portal?** — Computes TF-IDF vector for the input text and ranks the top non-zero feature weights.
21. **Explain forward propagation and backpropagation in your ANN.** — Forward propagation computes weighted sums + ReLU activations layer by layer to Softmax probabilities; backpropagation applies the chain rule from sparse categorical crossentropy loss to update weights via Adam.
22. **Why ReLU in hidden layers and Softmax at output?** — ReLU (`max(0, x)`) avoids vanishing gradients and is computationally cheap; Softmax converts logits into a 13-class probability distribution summing to 1.
23. **What is Dropout and why use it?** — Randomly zeroes 20–30% of activations during training to prevent co-adaptation and reduce overfitting.
24. **How does EarlyStopping work?** — Monitors `val_loss` and halts training if no improvement occurs for `patience=3` epochs, restoring the best weights.
25. **Why did you choose `Embedding + GlobalAveragePooling1D` instead of an LSTM?** — NYC 311 descriptors average `2.31` words; sequential recurrence adds CPU overhead without meaningful long-range dependency benefit.
26. **Did Deep Learning outperform Traditional ML?** — Feedforward ANN (`0.9978` accuracy) matched Tuned Logistic Regression (`0.9978`), demonstrating that on structured/short-text tabular data, linear TF-IDF models are equally accurate and much faster on CPU.
27. **Why use PostgreSQL with SQLAlchemy ORM?** — Enforces normalized relational integrity (foreign keys, unique constraints, indexes) and abstracts local PostgreSQL vs. cloud Neon PostgreSQL seamlessly.
28. **How are passwords stored securely?** — Hashed with **Argon2id** (`argon2-cffi`), resistant to GPU cracking and rainbow tables.
29. **How is RBAC enforced?** — Public registration hardcodes `role="CITIZEN"`; `repository.py` filters `citizen_id == user.id` for citizens and raises `PermissionError` on cross-user access or unauthorized admin updates.
30. **How do you prevent Streamlit from retraining models on every rerun?** — Models are trained offline and loaded once via `@st.cache_resource`.
31. **What is the difference between `@st.cache_data` and `@st.cache_resource`?** — `cache_data` serializes/caches DataFrames and JSONs; `cache_resource` caches unserializable singleton objects like ML models and DB connections.
32. **How do you distinguish historical data from live citizen complaints?** — Historical records live in `historical_grievances` / Parquet, while live submissions live in `complaints` with `is_demo` flags for demo records.
33. **Why not deploy Streamlit on Vercel?** — Streamlit requires a persistent WebSocket server, whereas Vercel is designed for serverless functions and static sites.
34. **What are the main limitations of your system?** — Survival bias in resolved-only regression, structured 311 phrases vs. free-form prose, English-only NLP, and population-reporting bias in hotspot density.
35. **How does `ColumnTransformer` prevent leakage?** — Encapsulates separate numeric/categorical/text transformers so `.fit()` is called only on `X_train` and `.transform()` on `X_test`.
36. **What is `sublinear_tf=True` in TfidfVectorizer?** — Replaces raw term frequency `tf` with `1 + log(tf)`, dampening the impact of repeated words.
37. **Why use `class_weight="balanced"`?** — Scales loss inversely proportional to class frequencies so minority complaint categories receive higher penalty when misclassified.
38. **What is `predict_proba` calibration?** — Logistic Regression outputs probability estimates via the logistic/softmax function, enabling confidence display in the Citizen Portal.
39. **What happens if a user submits an empty complaint?** — Input validation in `predictor.py` and `repository.py` raises `ValueError` and the UI displays a clear warning.
40. **How can a student reproduce all experiments?** — Run `acquire_dataset.py` → `run_phase2_eda.py` → `train_supervised.py` → `train_unsupervised.py` → `text_pipeline.py` → `train_dl.py` with `RANDOM_SEED=42`.
41. **What is `TransformedTargetRegressor`?** — A Scikit-learn wrapper that applies `log1p` to `y` before fitting and `expm1` to predictions automatically.
42. **What future enhancements would you propose?** — Multilingual Indic/Spanish NLP support, live municipal SLA integration, and active learning from admin category corrections.

---

## PART C: 5–10 MINUTE LIVE DEMONSTRATION SCRIPT

1. **[0:00–1:00] Landing Page & Architecture (`app.py`):** Introduce CivicPulse AI, point out the academic prototype disclaimer, and sign in with the Demo Citizen account (`citizen.demo@civicpulse.local`).
2. **[1:00–3:00] Citizen Portal (`1_Citizen_Portal.py`):** Enter a complaint (*"No heat in apartment building"*), click **Analyze with CivicPulse AI**, show the predicted category (`HEAT/HOT WATER`), confidence, `HPD` department routing, estimated resolution hours, rule-based priority (`HIGH`), and extracted TF-IDF keywords. Submit and copy the generated `CP-XXXXXXXX` Tracking ID, then look it up in **Track by ID**.
3. **[3:00–5:00] Municipal Admin Console (`2_Municipal_Admin.py`):** Sign out and sign in as Administrator. Show live KPI metrics, filter by `PENDING`, select the newly submitted complaint, override priority or assign department, update status to `IN_PROGRESS` with remarks, and export CSV.
4. **[5:00–7:00] Urban Intelligence (`3_Urban_Intelligence.py`):** Filter by borough/category, toggle between Heatmap Density and K-Means Spatial Clusters on the PyDeck map, show monthly/seasonal trends, and inspect Isolation Forest anomaly flags.
5. **[7:00–9:00] Model Performance & AI Labs (`4_AI_Prediction_Lab.py`, `5_Model_Performance_Lab.py`):** Show the 5-classifier & 5-regressor tables, confusion matrix, Keras ANN training curves, and Traditional ML vs. Deep Learning comparison.
6. **[9:00–10:00] Dataset Explorer & Closing (`6_Dataset_Explorer.py`):** Show the 75,000-row NYC 311 data dictionary, 300 DPI EDA figures, and summarize `pytest` verification.
