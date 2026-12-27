# CivicPulse AI — Known Limitations

This document transparently records technical, dataset, and scope limitations of the CivicPulse AI academic prototype.

1. **Academic Prototype Scope:** CivicPulse AI is an 8th-semester B.Tech CSE academic prototype and is not affiliated with any official municipal or government body.
2. **Historical vs. Live Data:** Historical training data originates from NYC Open Data (`erm2-nwe9`, 2024 stratified sample); newly registered complaints in the application are stored separately in PostgreSQL and clearly distinguished from historical records.
3. **Structured Descriptors vs. Free-Form Citizen Prose:** In NYC 311, the `descriptor` and `location_type` fields are standardized municipal taxonomy phrases (mean 2.31 words). Consequently, text classifiers achieve very high accuracy (~99.7%) on historical NYC 311 records, whereas free-form citizen complaints in live deployment exhibit greater linguistic variety and ambiguity.
4. **Short Text & LSTM Justification:** Because NYC 311 descriptors average 2.31 words, a lightweight `Embedding + GlobalAveragePooling1D + Dense` neural text classifier was selected over an LSTM, as sequential recurrence adds CPU latency without sequence-length benefit.
5. **Resolution Duration Survival Bias:** The regression models are trained exclusively on resolved historical records (`closed_date >= created_date`, capped at 720 hours / 30 days to mitigate extreme multi-year administrative backlog outliers). Open/pending backlog complaints are excluded from training, and predictions are statistical estimates rather than guaranteed SLAs.
6. **Rule-Based Priority Estimation:** NYC 311 does not include a ground-truth `priority` label column. Priority estimation (`HIGH`, `MEDIUM`, `LOW`) is implemented as a transparent, configurable rule-based heuristic that municipal administrators can override.
7. **Geospatial Density Interpretation:** Urban hotspot clusters (K-Means and DBSCAN) reflect *reported* complaint density, which is influenced by population density, smartphone/311 adoption, and reporting behavior rather than objective infrastructure failure rates alone.
8. **English-Only Support:** The NLP pipeline and lemmatizer support English text only.
9. **Local vs. Cloud PostgreSQL:** Local development targets PostgreSQL 18; cloud deployment requires a Neon PostgreSQL connection string in Streamlit Secrets.
