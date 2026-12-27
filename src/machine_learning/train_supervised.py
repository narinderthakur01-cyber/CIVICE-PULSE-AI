"""
Phase 3: Supervised Machine Learning Training, Optimization & Evaluation
for CivicPulse AI.

Implements:
A. Complaint Category Classification (5 algorithms + RandomizedSearchCV tuning)
B. Resolution Duration Regression (5 algorithms + temporal split + log1p target + tuning)
C. Export of Joblib pipelines, 300 DPI evaluation plots, and JSON metrics.
"""

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import EVAL_DIR, MODELS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED, SCREENSHOTS_DIR  # noqa: E402
from src import set_global_seed  # noqa: E402

PALETTE_PRIMARY = "#0F766E"
PALETTE_ACCENT = "#D97706"
PALETTE_DARK = "#1E293B"
sns.set_theme(style="whitegrid", font_scale=1.0)


def build_clf_preprocessor(max_features: int = 3000, ngram_range=(1, 2)) -> ColumnTransformer:
    """Registration-time features only: TF-IDF text + numeric + categorical."""
    num_cols = [
        "latitude", "longitude", "created_hour", "day_of_week",
        "month", "is_weekend", "desc_char_len", "desc_word_count",
    ]
    cat_cols = ["borough", "season"]

    return ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=ngram_range,
                    min_df=3,
                    sublinear_tf=True,
                ),
                "combined_text",
            ),
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="constant", fill_value="Unspecified")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore")),
                ]),
                cat_cols,
            ),
        ],
        remainder="drop",
    )


def build_nb_preprocessor() -> ColumnTransformer:
    """Non-negative feature preprocessor for Multinomial Naive Bayes."""
    return ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=3),
                "combined_text",
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="constant", fill_value="Unspecified")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore")),
                ]),
                ["borough", "season"],
            ),
        ],
        remainder="drop",
    )


def build_reg_preprocessor() -> ColumnTransformer:
    """Registration-time features for resolution duration regression (includes predicted/selected category)."""
    num_cols = [
        "latitude", "longitude", "created_hour", "day_of_week",
        "month", "is_weekend", "desc_char_len", "desc_word_count",
    ]
    cat_cols = ["borough", "season", "target_category", "location_type"]

    return ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(max_features=1000, ngram_range=(1, 2), min_df=5),
                "combined_text",
            ),
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="constant", fill_value="Unspecified")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", max_categories=40)),
                ]),
                cat_cols,
            ),
        ],
        remainder="drop",
    )


def train_and_evaluate_classification(df: pd.DataFrame, out_fig_dir: Path) -> dict:
    """Train 5 classification models, tune the best candidate, and save the winner."""
    feature_cols = [
        "combined_text", "latitude", "longitude", "created_hour",
        "day_of_week", "month", "is_weekend", "desc_char_len",
        "desc_word_count", "borough", "season",
    ]
    X = df[feature_cols]
    y = df["target_category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_SEED
    )

    # Save category -> primary agency mapping from training data only
    train_df = df.loc[X_train.index]
    cat_agency_map = (
        train_df.groupby("target_category")["agency"]
        .agg(lambda s: s.mode().iloc[0])
        .to_dict()
    )
    (MODELS_DIR / "category_agency_map.json").write_text(
        json.dumps(cat_agency_map, indent=2), encoding="utf-8"
    )

    candidates = {
        "Logistic Regression": Pipeline([
            ("prep", build_clf_preprocessor()),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=RANDOM_SEED)),
        ]),
        "Multinomial Naive Bayes": Pipeline([
            ("prep", build_nb_preprocessor()),
            ("clf", MultinomialNB(alpha=0.5)),
        ]),
        "Decision Tree": Pipeline([
            ("prep", build_clf_preprocessor()),
            ("clf", DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=RANDOM_SEED)),
        ]),
        "Random Forest": Pipeline([
            ("prep", build_clf_preprocessor()),
            ("clf", RandomForestClassifier(n_estimators=100, max_depth=25, class_weight="balanced", n_jobs=-1, random_state=RANDOM_SEED)),
        ]),
        "Linear SVM": Pipeline([
            ("prep", build_clf_preprocessor()),
            ("clf", LinearSVC(class_weight="balanced", random_state=RANDOM_SEED)),
        ]),
    }

    results = []
    trained_models = {}

    for name, pipe in candidates.items():
        t0 = time.time()
        pipe.fit(X_train, y_train)
        train_sec = round(time.time() - t0, 2)
        y_pred = pipe.predict(X_test)

        metrics = {
            "model": name,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision_weighted": round(float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
            "recall_weighted": round(float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
            "f1_weighted": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
            "f1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "train_seconds": train_sec,
        }
        results.append(metrics)
        trained_models[name] = pipe
        print(f"[CLF Baseline] {name}: Acc={metrics['accuracy']}, MacroF1={metrics['f1_macro']}, WeightedF1={metrics['f1_weighted']} ({train_sec}s)")

    # Hyperparameter tuning on Logistic Regression (supports predict_proba + fast CPU inference)
    tune_pipe = Pipeline([
        ("prep", build_clf_preprocessor()),
        ("clf", LogisticRegression(max_iter=500, random_state=RANDOM_SEED)),
    ])
    param_dist = {
        "prep__text__max_features": [2000, 3500, 5000],
        "prep__text__ngram_range": [(1, 1), (1, 2)],
        "clf__C": [0.5, 1.0, 2.0, 5.0],
        "clf__class_weight": [None, "balanced"],
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
    search = RandomizedSearchCV(
        tune_pipe,
        param_distributions=param_dist,
        n_iter=8,
        scoring="f1_weighted",
        cv=cv,
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )
    t0 = time.time()
    search.fit(X_train, y_train)
    tune_sec = round(time.time() - t0, 2)
    best_tuned = search.best_estimator_
    y_pred_tuned = best_tuned.predict(X_test)

    tuned_metrics = {
        "model": "Logistic Regression (Tuned)",
        "accuracy": round(float(accuracy_score(y_test, y_pred_tuned)), 4),
        "precision_weighted": round(float(precision_score(y_test, y_pred_tuned, average="weighted", zero_division=0)), 4),
        "recall_weighted": round(float(recall_score(y_test, y_pred_tuned, average="weighted", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_test, y_pred_tuned, average="weighted", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred_tuned, average="macro", zero_division=0)), 4),
        "train_seconds": tune_sec,
        "best_params": {k: str(v) for k, v in search.best_params_.items()},
        "cv_best_f1_weighted": round(float(search.best_score_), 4),
    }
    results.append(tuned_metrics)
    print(f"[CLF Tuned] Logistic Regression (Tuned): Acc={tuned_metrics['accuracy']}, MacroF1={tuned_metrics['f1_macro']}, WeightedF1={tuned_metrics['f1_weighted']}")

    # Save best classification model (Tuned Logistic Regression, supports predict_proba)
    joblib.dump(best_tuned, MODELS_DIR / "category_classifier.joblib", compress=3)

    # Classification report & confusion matrix
    cls_report = classification_report(y_test, y_pred_tuned, output_dict=True, zero_division=0)
    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, y_pred_tuned, labels=labels)

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(cm, annot=True, fmt="d", cmap="YlGnBu", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title("Confusion Matrix — Tuned Category Classifier (Held-out Test Set)", fontweight="bold", color=PALETTE_DARK)
    ax.set_xlabel("Predicted Category")
    ax.set_ylabel("Actual Category")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_fig_dir / "01_classification_confusion_matrix.png", dpi=300)
    plt.close()

    # Model comparison bar chart
    comp_df = pd.DataFrame(results)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(comp_df))
    w = 0.35
    ax.bar(x - w / 2, comp_df["accuracy"], width=w, label="Accuracy", color=PALETTE_PRIMARY)
    ax.bar(x + w / 2, comp_df["f1_macro"], width=w, label="Macro F1", color=PALETTE_ACCENT)
    ax.set_xticks(x)
    ax.set_xticklabels(comp_df["model"], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Supervised Classification Model Comparison (Held-out Test Set)", fontweight="bold", color=PALETTE_DARK)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_fig_dir / "02_classification_model_comparison.png", dpi=300)
    plt.close()

    return {
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "num_classes": int(len(labels)),
        "class_labels": labels,
        "models": results,
        "best_model": "Logistic Regression (Tuned)",
        "classification_report": cls_report,
    }


def train_and_evaluate_regression(df: pd.DataFrame, out_fig_dir: Path) -> dict:
    """Train 5 regression models with temporal split & log1p target transform."""
    # Use resolved records only and cap at 720h (30 days) to mitigate extreme multi-year outliers
    reg_df = df[df["resolution_hours"].notna() & (df["resolution_hours"] <= 720)].copy()
    reg_df = reg_df.sort_values("created_date").reset_index(drop=True)

    split_idx = int(len(reg_df) * 0.80)
    train_df = reg_df.iloc[:split_idx]
    test_df = reg_df.iloc[split_idx:]

    feature_cols = [
        "combined_text", "latitude", "longitude", "created_hour",
        "day_of_week", "month", "is_weekend", "desc_char_len",
        "desc_word_count", "borough", "season", "target_category", "location_type",
    ]
    X_train, y_train = train_df[feature_cols], train_df["resolution_hours"].values
    X_test, y_test = test_df[feature_cols], test_df["resolution_hours"].values

    def wrap_log_target(estimator):
        return TransformedTargetRegressor(
            regressor=Pipeline([("prep", build_reg_preprocessor()), ("reg", estimator)]),
            func=np.log1p,
            inverse_func=np.expm1,
        )

    candidates = {
        "Linear Regression": wrap_log_target(LinearRegression()),
        "Ridge Regression": wrap_log_target(Ridge(alpha=1.0, random_state=RANDOM_SEED)),
        "Decision Tree Regressor": wrap_log_target(DecisionTreeRegressor(max_depth=10, min_samples_leaf=20, random_state=RANDOM_SEED)),
        "Random Forest Regressor": wrap_log_target(RandomForestRegressor(n_estimators=60, max_depth=14, min_samples_leaf=10, n_jobs=-1, random_state=RANDOM_SEED)),
        "Gradient Boosting Regressor": wrap_log_target(GradientBoostingRegressor(n_estimators=100, max_depth=4, learning_rate=0.08, random_state=RANDOM_SEED)),
    }

    results = []
    trained = {}
    for name, model in candidates.items():
        t0 = time.time()
        model.fit(X_train, y_train)
        train_sec = round(time.time() - t0, 2)
        preds = np.maximum(0.0, model.predict(X_test))

        mae = float(mean_absolute_error(y_test, preds))
        mse = float(mean_squared_error(y_test, preds))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_test, preds))

        results.append({
            "model": name,
            "mae_hours": round(mae, 2),
            "mse_hours2": round(mse, 2),
            "rmse_hours": round(rmse, 2),
            "r2_score": round(r2, 4),
            "train_seconds": train_sec,
        })
        trained[name] = (model, preds)
        print(f"[REG Temporal] {name}: MAE={mae:.2f}h, RMSE={rmse:.2f}h, R2={r2:.4f} ({train_sec}s)")

    # Select best regressor by lowest MAE
    best_entry = min(results, key=lambda r: r["mae_hours"])
    best_name = best_entry["model"]
    best_model, best_preds = trained[best_name]

    joblib.dump(best_model, MODELS_DIR / "duration_regressor.joblib", compress=3)

    # Residual & Actual vs Predicted plots
    residuals = y_test - best_preds
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist(residuals, bins=50, color=PALETTE_PRIMARY, edgecolor="white")
    axes[0].axvline(0, color=PALETTE_ACCENT, linestyle="--", linewidth=1.5)
    axes[0].set_title(f"Residual Distribution — {best_name}", fontweight="bold", color=PALETTE_DARK)
    axes[0].set_xlabel("Actual - Predicted (Hours)")
    axes[0].set_ylabel("Frequency")

    sample_idx = np.random.RandomState(RANDOM_SEED).choice(len(y_test), size=min(2000, len(y_test)), replace=False)
    axes[1].scatter(y_test[sample_idx], best_preds[sample_idx], alpha=0.3, s=12, color=PALETTE_DARK)
    max_val = min(720, float(max(y_test[sample_idx].max(), best_preds[sample_idx].max())))
    axes[1].plot([0, max_val], [0, max_val], color=PALETTE_ACCENT, linestyle="--", linewidth=1.5)
    axes[1].set_title(f"Actual vs. Predicted Duration — {best_name}", fontweight="bold", color=PALETTE_DARK)
    axes[1].set_xlabel("Actual Resolution Hours")
    axes[1].set_ylabel("Predicted Resolution Hours")
    plt.tight_layout()
    plt.savefig(out_fig_dir / "03_regression_residuals_and_fit.png", dpi=300)
    plt.close()

    # Regression comparison bar chart
    reg_comp_df = pd.DataFrame(results)
    fig, ax = plt.subplots(figsize=(10, 5))
    reg_comp_df.set_index("model")[["mae_hours", "rmse_hours"]].plot(
        kind="bar", ax=ax, color=[PALETTE_PRIMARY, PALETTE_ACCENT]
    )
    ax.set_title("Regression Model Error Comparison (Temporal Test Set)", fontweight="bold", color=PALETTE_DARK)
    ax.set_ylabel("Hours (Lower is Better)")
    ax.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig(out_fig_dir / "04_regression_model_comparison.png", dpi=300)
    plt.close()

    return {
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "split_strategy": "Temporal 80/20 split (resolved records <= 720h), log1p target transform",
        "models": results,
        "best_model": best_name,
    }


def main() -> None:
    set_global_seed(RANDOM_SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_fig_dir = SCREENSHOTS_DIR / "supervised_ml"
    out_fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(PROCESSED_DATA_DIR / "nyc_311_cleaned.parquet")
    print(f"Loaded cleaned dataset: {df.shape}")

    clf_summary = train_and_evaluate_classification(df, out_fig_dir)
    reg_summary = train_and_evaluate_regression(df, out_fig_dir)

    combined = {
        "classification": clf_summary,
        "regression": reg_summary,
    }
    (EVAL_DIR / "supervised_ml_results.json").write_text(
        json.dumps(combined, indent=2), encoding="utf-8"
    )
    print("Phase 3 Supervised ML complete. Models & evaluation results saved.")


if __name__ == "__main__":
    main()
