"""
Phase 5: Natural Language Processing Pipeline for CivicPulse AI.

Provides:
- Reusable text normalization, tokenization, stopword removal, and lemmatization
- Bag of Words vs. TF-IDF (Unigram & Bigram) text-only classification benchmark
- Keyword extraction utility for Citizen Portal and AI Lab
"""

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import seaborn as sns
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import EVAL_DIR, MODELS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED, SCREENSHOTS_DIR  # noqa: E402
from src import set_global_seed  # noqa: E402

PALETTE_PRIMARY = "#0F766E"
PALETTE_ACCENT = "#D97706"
PALETTE_DARK = "#1E293B"
sns.set_theme(style="whitegrid", font_scale=1.0)

nltk.data.path.insert(0, str(PROJECT_ROOT / ".venv" / "nltk_data"))
_LEMMATIZER = WordNetLemmatizer()
try:
    _STOPWORDS = set(stopwords.words("english"))
except LookupError:
    _STOPWORDS = set(ENGLISH_STOP_WORDS)


def preprocess_text(text: str) -> str:
    """Normalize, tokenize, remove stopwords, and lemmatize grievance text."""
    if not isinstance(text, str):
        return ""
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", text.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    try:
        tokens = word_tokenize(cleaned)
    except LookupError:
        tokens = cleaned.split()
    filtered = []
    for tok in tokens:
        if tok not in _STOPWORDS and len(tok) > 1:
            try:
                filtered.append(_LEMMATIZER.lemmatize(tok))
            except LookupError:
                filtered.append(tok)
    return " ".join(filtered)


def extract_top_keywords(text: str, tfidf_vectorizer: TfidfVectorizer, top_k: int = 5) -> List[Tuple[str, float]]:
    """Extract top TF-IDF weighted keywords/n-grams from a single complaint string."""
    processed = preprocess_text(text)
    if not processed:
        return []
    vec = tfidf_vectorizer.transform([processed])
    if vec.nnz == 0:
        return []
    feature_names = tfidf_vectorizer.get_feature_names_out()
    scores = vec.toarray()[0]
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [
        (str(feature_names[i]), round(float(scores[i]), 4))
        for i in top_indices
        if scores[i] > 0
    ]


def run_nlp_experiments() -> None:
    set_global_seed(RANDOM_SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_fig_dir = SCREENSHOTS_DIR / "nlp"
    out_fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(PROCESSED_DATA_DIR / "nyc_311_cleaned.parquet")
    df["processed_text"] = df["combined_text"].apply(preprocess_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["processed_text"],
        df["target_category"],
        test_size=0.20,
        stratify=df["target_category"],
        random_state=RANDOM_SEED,
    )

    pipelines = {
        "BoW + Logistic Regression": Pipeline([
            ("vec", CountVectorizer(max_features=3000, min_df=3)),
            ("clf", LogisticRegression(max_iter=500, random_state=RANDOM_SEED)),
        ]),
        "TF-IDF (Unigram) + Logistic Regression": Pipeline([
            ("vec", TfidfVectorizer(max_features=3000, ngram_range=(1, 1), min_df=3)),
            ("clf", LogisticRegression(max_iter=500, random_state=RANDOM_SEED)),
        ]),
        "TF-IDF (1-2 N-gram) + Logistic Regression": Pipeline([
            ("vec", TfidfVectorizer(max_features=4000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=500, random_state=RANDOM_SEED)),
        ]),
        "TF-IDF (1-2 N-gram) + Multinomial NB": Pipeline([
            ("vec", TfidfVectorizer(max_features=4000, ngram_range=(1, 2), min_df=3)),
            ("clf", MultinomialNB(alpha=0.5)),
        ]),
    }

    results = []
    best_pipe = None
    best_f1 = -1.0
    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = round(float(accuracy_score(y_test, preds)), 4)
        f1_w = round(float(f1_score(y_test, preds, average="weighted", zero_division=0)), 4)
        f1_m = round(float(f1_score(y_test, preds, average="macro", zero_division=0)), 4)
        results.append({"model": name, "accuracy": acc, "f1_weighted": f1_w, "f1_macro": f1_m})
        print(f"[NLP] {name}: Acc={acc}, MacroF1={f1_m}, WeightedF1={f1_w}")
        if f1_w > best_f1:
            best_f1 = f1_w
            best_pipe = pipe

    joblib.dump(best_pipe, MODELS_DIR / "nlp_text_classifier.joblib", compress=3)

    # Save 5 real examples of raw -> processed -> top keywords
    tfidf_vec: TfidfVectorizer = best_pipe.named_steps["vec"]
    examples = []
    for raw_txt, proc_txt, cat in zip(
        df["combined_text"].head(6),
        df["processed_text"].head(6),
        df["target_category"].head(6),
    ):
        examples.append({
            "raw_text": raw_txt,
            "processed_text": proc_txt,
            "actual_category": cat,
            "top_keywords": extract_top_keywords(raw_txt, tfidf_vec, top_k=4),
        })

    # Plot NLP model comparison
    res_df = pd.DataFrame(results)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(res_df))
    w = 0.35
    ax.bar(x - w / 2, res_df["accuracy"], width=w, label="Accuracy", color=PALETTE_PRIMARY)
    ax.bar(x + w / 2, res_df["f1_macro"], width=w, label="Macro F1", color=PALETTE_ACCENT)
    ax.set_xticks(x)
    ax.set_xticklabels(res_df["model"], rotation=15, ha="right")
    ax.set_ylim(0, 1.0)
    ax.set_title("NLP Text-Only Classification Comparison (BoW vs TF-IDF N-grams)", fontweight="bold", color=PALETTE_DARK)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_fig_dir / "01_nlp_model_comparison.png", dpi=300)
    plt.close()

    nlp_summary = {
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "vocab_size": int(len(tfidf_vec.vocabulary_)),
        "models": results,
        "preprocessing_examples": examples,
    }
    (EVAL_DIR / "nlp_results.json").write_text(
        json.dumps(nlp_summary, indent=2), encoding="utf-8"
    )
    print("Phase 5 NLP complete.")


if __name__ == "__main__":
    run_nlp_experiments()
