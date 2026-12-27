# CivicPulse AI — Technical Decisions Log

This file records key architectural, data science, and engineering decisions made during development, along with their rationale.

| ID | Phase | Decision | Rationale |
|----|-------|----------|-----------|
| D-01 | Setup | Python 3.13.3 with `.venv --system-site-packages` | System already has TensorFlow 2.20, Scikit-learn 1.8, Pandas 2.3, Streamlit 1.56, SQLAlchemy 2.1, Argon2-cffi 25.1, and Pytest 9.2 installed. Using `--system-site-packages` avoids redundant 1GB+ downloads while isolating additional packages cleanly. |
| D-02 | Setup | Global random seed `42` | Ensures reproducibility across NumPy, Scikit-learn, TensorFlow, and sampling scripts. |
| D-03 | Phase 1 | Selected NYC 311 Service Requests (`erm2-nwe9`) via official NYC Open Data SODA API | Kaggle API credentials (`~/.kaggle/kaggle.json`) are not configured on the host, and several Kaggle civic grievance datasets are synthetic. NYC 311 is a real-world, ODbL-licensed municipal dataset (also mirrored on Kaggle) with 75,000 reproducible records, timestamps, agencies, complaint types, descriptors, and latitude/longitude coordinates. |
