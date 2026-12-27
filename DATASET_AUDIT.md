# CivicPulse AI — Phase 1 Dataset Audit Report

## 1. Selected Primary Dataset

- **Dataset Name:** NYC 311 Service Requests (2024 Full-Year Stratified Monthly Sample)
- **Original Source:** New York City Open Data (Socrata Dataset UID: `erm2-nwe9`)
- **Source URL:** https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2010-to-Present/erm2-nwe9
- **API Endpoint:** `https://data.cityofnewyork.us/resource/erm2-nwe9.csv`
- **License:** Open Data Commons Open Database License (ODbL) — permits free academic and software usage with attribution.
- **Acquisition Script:** [acquire_dataset.py](file:///c:/Users/narin/OneDrive/Attachments/Desktop/CivicsSense-AI/scripts/acquire_dataset.py)
- **Reproducible Sampling Procedure:** 6,250 records per month across all 12 months of calendar year 2024 (`$order=created_date ASC`, `$limit=6250`), yielding **75,000** real-world records (`0` duplicate rows, `0` duplicate `unique_key`s).
- **Kaggle Note:** Kaggle API credentials (`~/.kaggle/kaggle.json`) were not configured on the host, and several Kaggle civic grievance datasets reviewed were synthetic. NYC 311 is an authentic, verifiable municipal dataset (also mirrored on Kaggle) acquired directly from the official NYC Open Data portal.

---

## 2. Dataset Feasibility Matrix

| Candidate Dataset | Source & License | Text Availability | Coordinates | Timestamps (Open/Close) | Department / Agency | Real-World Authenticity | Decision |
|---|---|---|---|---|---|---|---|
| **NYC 311 (`erm2-nwe9`)** | NYC Open Data (ODbL) | Short structured `descriptor` (avg 2.31 words) + `location_type` | Yes (98.3% valid NYC bbox) | Yes (`created_date`, `closed_date`) | Yes (15 agencies) | 100% real municipal records | **Selected** |
| Chicago 311 (`v6vf-nfxy`) | Chicago Data Portal (Open) | Minimal text (`sr_type`, `sr_short_code` only) | Yes | Yes | Yes | Real | Rejected (weaker text signal) |
| San Francisco 311 (`vw6y-z8j6`) | DataSF (ODbL) | Short `service_details` | Yes | Yes | Yes | Real | Backup option |
| Kaggle Synthetic Grievance CSVs | Kaggle | Synthetic paragraphs | Synthetic/None | Synthetic/None | Synthetic | Synthetic | Rejected (violates real-data requirement) |

---

## 3. Data Dictionary (16 Acquired Columns)

| Column | Data Type | Null % | Unique Values | Usage & Leakage Policy |
|---|---|---|---|---|
| `unique_key` | `int64` | 0.00% | 75,000 | Primary record identifier (excluded from ML features) |
| `created_date` | `datetime` | 0.00% | 61,640 | Registration timestamp; used for hour, day, month, season |
| `closed_date` | `datetime` | 1.94% | 59,243 | Post-submission resolution timestamp; target derivation only |
| `agency` | `object` | 0.00% | 15 | Responding municipal agency acronym (excluded from category ML input to prevent leakage) |
| `agency_name` | `object` | 0.00% | 15 | Full responding agency name |
| `complaint_type` | `object` | 0.00% | 162 | **Target variable** for Supervised Classification (Top 12 + `Other`) |
| `descriptor` | `object` | 3.67% | 694 | Short text grievance descriptor (NLP & Classification input) |
| `location_type` | `object` | 12.17% | 100 | Premise context (e.g., `Street/Sidewalk`, `Residential Building`) |
| `incident_zip` | `float64` | 1.05% | 225 | Postal ZIP code |
| `incident_address` | `object` | 3.40% | 43,100 | Street address (stored for display/DB, not raw OHE) |
| `street_name` | `object` | 3.41% | 5,221 | Street name |
| `borough` | `object` | 0.00% | 6 | NYC Borough (`BROOKLYN`, `QUEENS`, `MANHATTAN`, `BRONX`, `STATEN ISLAND`, `Unspecified`) |
| `status` | `object` | 0.00% | 6 | Post-submission status (`Closed`, `In Progress`, etc.) — **excluded from registration ML** |
| `resolution_description` | `object` | 2.01% | 457 | Post-submission resolution notes — **excluded from registration ML** |
| `latitude` | `float64` | 1.73% | 45,060 | WGS84 Latitude (validated within NYC bbox `40.47–40.92`) |
| `longitude` | `float64` | 1.73% | 45,059 | WGS84 Longitude (validated within NYC bbox `-74.26–-73.70`) |

---

## 4. Data Quality & Task Suitability Findings

1. **Duplicates:** `0` duplicate rows and `0` duplicate `unique_key` identifiers.
2. **Geographical Validity:** `73,702` out of `75,000` records (`98.3%`) have valid coordinates inside the NYC bounding box.
3. **Resolution Duration:** `73,516` records have valid non-negative resolution durations (`closed_date >= created_date`). `31` records had negative durations (`closed_date < created_date`) and are filtered out as clock/entry anomalies.
   - **Median:** `9.47` hours | **Mean:** `357.19` hours | **90th Percentile:** `592.34` hours | **99th Percentile:** `7,650.53` hours | **Max:** `25,139.89` hours.
   - Because resolution duration is heavily right-skewed, log-transformation (`log1p`) and outlier-handling strategies will be evaluated in Phase 3B.
4. **NLP & Deep Learning Suitability:** `descriptor` is non-empty for `96.33%` of records, with a mean of `2.31` words (median `2.0`, max `10`). Because descriptions are short structured phrases rather than long prose paragraphs, we combine `descriptor + location_type` for TF-IDF N-gram classification and evaluate a Feedforward ANN and a lightweight Neural Text Classifier rather than assuming a deep LSTM is required.
5. **Priority Estimation:** NYC 311 does not include a ground-truth `priority` label column. Therefore, priority estimation is implemented as a transparent, configurable **rule-based heuristic** (Phase 3C) rather than a fabricated ML classifier.
