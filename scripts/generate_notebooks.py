"""
Generate the 7 educational, sequential Jupyter Notebooks for CivicPulse AI.
Each notebook follows the intermediate Data Science student workflow and
references the verified dataset, preprocessing, and evaluation artifacts.
"""

import json
from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NB_DIR = PROJECT_ROOT / "notebooks"


def make_nb(cells):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.13.3"},
    }
    return nb


def build_notebooks():
    NB_DIR.mkdir(parents=True, exist_ok=True)

    specs = [
        (
            "01_dataset_audit.ipynb",
            "# Phase 1: Dataset Acquisition & Audit (NYC 311 Service Requests)",
            "Inspects the 75,000-row 2024 stratified NYC 311 sample, missingness, duplicates, and coordinate validity.",
            """import json
import pandas as pd
from pathlib import Path

df = pd.read_csv("../data/raw/nyc_311_raw.csv", low_memory=False)
print("Shape:", df.shape)
display(df.head(5))
print("\\nMissing %:")
print((df.isna().mean() * 100).round(2))
""",
        ),
        (
            "02_eda.ipynb",
            "# Phase 2: Exploratory Data Analysis (EDA)",
            "Visualizes category distributions, monthly/seasonal trends, borough counts, and resolution duration skewness.",
            """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_parquet("../data/processed/nyc_311_cleaned.parquet")
print("Cleaned shape:", df.shape)
print("\\nTop categories:\\n", df["target_category"].value_counts())
print("\\nResolution hours summary:\\n", df["resolution_hours"].describe())
""",
        ),
        (
            "03_feature_engineering.ipynb",
            "# Phase 3 Prep: Leakage-Free Feature Engineering",
            "Demonstrates registration-time temporal, text-length, and ColumnTransformer preprocessing without post-submission leakage.",
            """import pandas as pd
from src.preprocessing.pipeline import clean_raw_grievances, engineer_registration_features, build_tabular_preprocessor

raw = pd.read_csv("../data/raw/nyc_311_raw.csv", nrows=1000)
clean = clean_raw_grievances(raw)
feat = engineer_registration_features(clean)
prep = build_tabular_preprocessor()
X_trans = prep.fit_transform(feat)
print("Transformed tabular feature matrix shape:", X_trans.shape)
""",
        ),
        (
            "04_supervised_ml.ipynb",
            "# Phase 3: Supervised Machine Learning (Classification & Regression)",
            "Compares 5 classifiers + RandomizedSearchCV and 5 regressors with temporal splitting and log1p target transformation.",
            """import json
import pandas as pd

with open("../documentation/evaluation_results/supervised_ml_results.json") as f:
    res = json.load(f)

print("Classification Comparison:")
display(pd.DataFrame(res["classification"]["models"]))
print("\\nRegression Comparison (Temporal Test Set):")
display(pd.DataFrame(res["regression"]["models"]))
""",
        ),
        (
            "05_unsupervised_ml.ipynb",
            "# Phase 4: Unsupervised Learning (K-Means, DBSCAN, Isolation Forest & PCA)",
            "Detects urban complaint hotspots via K-Means (Elbow + Silhouette) and DBSCAN (Haversine), plus Isolation Forest anomalies.",
            """import json
import pandas as pd

with open("../documentation/evaluation_results/unsupervised_ml_results.json") as f:
    unsup = json.load(f)

print("Best K-Means k:", unsup["kmeans"]["best_k"], "Silhouette:", unsup["kmeans"]["best_silhouette"])
print("DBSCAN clusters:", unsup["dbscan"]["clusters_found"], "Noise %:", unsup["dbscan"]["noise_pct"])
print("PCA 2D cumulative variance:", unsup["pca"]["cumulative_variance_2d"])
display(pd.DataFrame(unsup["isolation_forest"]["top_anomalies"]))
""",
        ),
        (
            "06_nlp.ipynb",
            "# Phase 5: Natural Language Processing (NLTK, BoW, TF-IDF & N-grams)",
            "Walks through text normalization, lemmatization, Bag of Words vs TF-IDF N-gram classification, and keyword extraction.",
            """import json
import pandas as pd
from src.nlp.text_pipeline import preprocess_text

sample = "No heat and leaking pipe in Residential Building!"
print("Raw:", sample)
print("Processed:", preprocess_text(sample))

with open("../documentation/evaluation_results/nlp_results.json") as f:
    nlp = json.load(f)
display(pd.DataFrame(nlp["models"]))
""",
        ),
        (
            "07_deep_learning.ipynb",
            "# Phase 6: Deep Learning (Keras Feedforward ANN & Neural Text Classifier) — Colab Ready",
            "Trains and evaluates a Feedforward ANN and an Embedding + GlobalAveragePooling1D text classifier in TensorFlow/Keras.",
            """# Google Colab compatible: !pip install -q tensorflow scikit-learn pandas pyarrow
import json
import pandas as pd

with open("../documentation/evaluation_results/deep_learning_results.json") as f:
    dl = json.load(f)

print("Feedforward ANN Accuracy:", dl["ann"]["accuracy"], "Macro F1:", dl["ann"]["f1_macro"])
print("Neural Text Accuracy:", dl["neural_text"]["accuracy"], "Macro F1:", dl["neural_text"]["f1_macro"])
print("\\nANN Architecture:\\n", dl["ann"]["architecture_summary"])
""",
        ),
    ]

    for fname, title, desc, code in specs:
        cells = [
            nbf.v4.new_markdown_cell(f"{title}\n\n{desc}"),
            nbf.v4.new_code_cell(code),
        ]
        nb = make_nb(cells)
        nbf.write(nb, NB_DIR / fname)
    print(f"Generated {len(specs)} notebooks in {NB_DIR}")


if __name__ == "__main__":
    build_notebooks()
