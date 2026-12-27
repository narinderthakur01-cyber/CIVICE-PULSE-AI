# CivicPulse AI — Student Ownership & Reproduction Guide

This guide explains what problem each module solves, why specific algorithms were selected, how the code works, and how you can independently reproduce, modify, and defend every component during your B.Tech CSE project viva.

---

## 1. Reproducible Dataset Acquisition (`scripts/acquire_dataset.py`)
- **Problem Solved:** Acquires 75,000 real-world NYC 311 municipal grievance records across all 12 months of 2024 (6,250 rows/month) using the public Socrata SODA API without needing private API keys.
- **Why Stratified Monthly Sampling:** Simply taking the first 75,000 rows of 2024 only captures ~9 days of January. Sampling 6,250 rows per month captures genuine seasonal and monthly patterns across Winter, Spring, Summer, and Autumn.
- **How to Reproduce:** `python scripts/acquire_dataset.py` followed by `python scripts/audit_dataset.py`.

## 2. Leakage-Free Preprocessing & EDA (`src/preprocessing/pipeline.py`, `scripts/run_phase2_eda.py`)
- **Problem Solved:** Cleans raw timestamps, validates coordinates within the NYC bounding box (`40.47–40.92`, `-74.26–-73.70`), filters negative resolution duration anomalies, and engineers registration-time features (`created_hour`, `day_of_week`, `month`, `season`, `is_weekend`, `desc_char_len`, `desc_word_count`).
- **Anti-Leakage Rule:** Post-submission fields (`closed_date`, `status`, `resolution_description`, `agency`) are never used as registration-time model inputs. All `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, and `TfidfVectorizer` objects are wrapped inside Scikit-learn `ColumnTransformer` / `Pipeline` objects and fitted strictly on training splits.

## 3. Supervised Machine Learning (`src/machine_learning/train_supervised.py`)
- **Classification (Phase 3A):** Compares 5 algorithms (Logistic Regression, Multinomial Naive Bayes, Decision Tree, Random Forest, Linear SVM) on an 80/20 stratified split, followed by 3-fold `StratifiedKFold` `RandomizedSearchCV` on Logistic Regression. Logistic Regression is selected for production because it combines high F1, calibrated `predict_proba` confidence scores, and sub-millisecond CPU inference.
- **Regression (Phase 3B):** Compares 5 regressors (Linear, Ridge, Decision Tree, Random Forest, Gradient Boosting) on a **temporal 80/20 split** (first 80% chronologically = train, last 20% = test). Because resolution duration is heavily right-skewed, we wrap each regressor in `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` and clip predictions at `>= 0`.
- **Priority Rules (Phase 3C — `src/inference/priority_rules.py`):** Because NYC 311 lacks ground-truth priority labels, priority is computed transparently using category severity and emergency keywords, and administrators can override it in the console.

## 4. Unsupervised Machine Learning (`src/clustering/train_unsupervised.py`)
- **K-Means:** Evaluates `k = 2..10` using Inertia (Elbow) and Silhouette Score on standardized coordinates.
- **DBSCAN:** Uses `metric="haversine"` with `eps = 0.5 km / 6371.0` radians to discover dense urban hotspots while separating isolated noise (`-1`).
- **Isolation Forest & PCA:** Aggregates daily borough profiles (`complaint_count`, `unique_categories`, `median_res_hours`, `weekend_share`), flags the top 5% anomalous profiles as investigation signals, and projects them onto 2 PCA components.

## 5. Natural Language Processing (`src/nlp/text_pipeline.py`)
- **Workflow:** Regex normalization → NLTK `word_tokenize` → Stopword removal → `WordNetLemmatizer` → Bag of Words vs. TF-IDF (Unigram & Bigram).
- **Keyword Extraction:** `extract_top_keywords()` inspects non-zero TF-IDF weights on a single complaint to highlight the top contributing terms in the Citizen Portal and AI Lab.

## 6. Deep Learning (`src/deep_learning/train_dl.py`)
- **Feedforward ANN:** `Input → Dense(128, relu) → Dropout(0.3) → Dense(64, relu) → Dropout(0.2) → Dense(13, softmax)` trained with Adam (`1e-3`), `sparse_categorical_crossentropy`, and `EarlyStopping(patience=3)`.
- **Neural Text Classifier:** `TextVectorization → Embedding(32) → GlobalAveragePooling1D → Dense(64, relu) → Dropout(0.3) → Softmax`. Chosen over an LSTM because NYC 311 descriptors average `2.31` words.

## 7. Database & Authentication (`src/database/`, `src/authentication/auth.py`)
- **Normalized Schema:** `users`, `departments`, `complaints`, `complaint_status_history`, `model_predictions`, `model_metadata`, and `historical_grievances`.
- **Security:** Passwords are hashed with **Argon2id** (`argon2-cffi`). Public registration hardcodes `role="CITIZEN"`. Repository queries enforce that citizens only view their own complaints.

## 8. Verification & Exercises for the Student
1. Run `pytest -v` to verify all unit and integration tests pass.
2. Open `notebooks/04_supervised_ml.ipynb` and change `top_n=12` to `top_n=15` in preprocessing to observe how class granularity affects Macro F1.
3. Inspect `src/inference/priority_rules.py` and add a new municipal keyword to see how the Citizen Portal priority assessment updates immediately without retraining ML models.
