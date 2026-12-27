"""
Phase 6: Deep Learning Models (Feedforward ANN & Neural Text Classifier)
using TensorFlow / Keras for CivicPulse AI.

Uses the exact same 80/20 stratified split (RANDOM_SEED=42) as Phase 3
so Traditional ML vs. Deep Learning comparisons are strictly fair.
"""

import io
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib_cache"))
os.environ.setdefault("KERAS_HOME", str(PROJECT_ROOT / ".keras_cache"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import tensorflow as tf  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler  # noqa: E402
from tensorflow import keras  # noqa: E402
from tensorflow.keras import layers  # noqa: E402

from config.settings import EVAL_DIR, MODELS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED, SCREENSHOTS_DIR  # noqa: E402
from src import set_global_seed  # noqa: E402

PALETTE_PRIMARY = "#0F766E"
PALETTE_ACCENT = "#D97706"
PALETTE_DARK = "#1E293B"
sns.set_theme(style="whitegrid", font_scale=1.0)


def capture_summary(model: keras.Model) -> str:
    buf = io.StringIO()
    model.summary(print_fn=lambda line: buf.write(line + "\n"))
    return buf.getvalue()


def plot_history(history: keras.callbacks.History, title_prefix: str, out_path: Path) -> None:
    hist = history.history
    epochs = range(1, len(hist["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(epochs, hist["loss"], marker="o", label="Train Loss", color=PALETTE_PRIMARY)
    axes[0].plot(epochs, hist["val_loss"], marker="s", label="Val Loss", color=PALETTE_ACCENT)
    axes[0].set_title(f"{title_prefix} — Loss Curve", fontweight="bold", color=PALETTE_DARK)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Sparse Categorical Crossentropy")
    axes[0].legend()

    axes[1].plot(epochs, hist["accuracy"], marker="o", label="Train Accuracy", color=PALETTE_PRIMARY)
    axes[1].plot(epochs, hist["val_accuracy"], marker="s", label="Val Accuracy", color=PALETTE_ACCENT)
    axes[1].set_title(f"{title_prefix} — Accuracy Curve", fontweight="bold", color=PALETTE_DARK)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def run_deep_learning() -> None:
    set_global_seed(RANDOM_SEED, include_tf=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_fig_dir = SCREENSHOTS_DIR / "deep_learning"
    out_fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(PROCESSED_DATA_DIR / "nyc_311_cleaned.parquet")

    le = LabelEncoder()
    y_all = le.fit_transform(df["target_category"])
    num_classes = len(le.classes_)
    joblib.dump(le, MODELS_DIR / "label_encoder.joblib", compress=3)

    feature_cols = [
        "combined_text", "latitude", "longitude", "created_hour",
        "day_of_week", "month", "is_weekend", "desc_char_len",
        "desc_word_count", "borough", "season",
    ]
    X_train_df, X_test_df, y_train, y_test = train_test_split(
        df[feature_cols], y_all, test_size=0.20, stratify=y_all, random_state=RANDOM_SEED
    )

    # --- Model 1: Feedforward ANN on TF-IDF + Tabular Features ---
    num_cols = [
        "latitude", "longitude", "created_hour", "day_of_week",
        "month", "is_weekend", "desc_char_len", "desc_word_count",
    ]
    ann_prep = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(max_features=1200, ngram_range=(1, 2), min_df=5), "combined_text"),
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Unspecified")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), ["borough", "season"]),
        ],
        remainder="drop",
    )
    X_train_ann = ann_prep.fit_transform(X_train_df).toarray().astype("float32")
    X_test_ann = ann_prep.transform(X_test_df).toarray().astype("float32")
    joblib.dump(ann_prep, MODELS_DIR / "ann_preprocessor.joblib", compress=3)

    ann_model = keras.Sequential([
        layers.Input(shape=(X_train_ann.shape[1],)),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.30),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.20),
        layers.Dense(num_classes, activation="softmax"),
    ], name="CivicPulse_Feedforward_ANN")

    ann_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True
    )

    t0 = time.time()
    ann_hist = ann_model.fit(
        X_train_ann, y_train,
        validation_split=0.15,
        epochs=15,
        batch_size=256,
        callbacks=[early_stop],
        verbose=1,
    )
    ann_train_sec = round(time.time() - t0, 2)
    ann_probs = ann_model.predict(X_test_ann, batch_size=512, verbose=0)
    ann_preds = np.argmax(ann_probs, axis=1)

    ann_metrics = {
        "model": "Feedforward ANN (Keras)",
        "accuracy": round(float(accuracy_score(y_test, ann_preds)), 4),
        "f1_weighted": round(float(f1_score(y_test, ann_preds, average="weighted", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_test, ann_preds, average="macro", zero_division=0)), 4),
        "epochs_trained": len(ann_hist.history["loss"]),
        "train_seconds": ann_train_sec,
        "final_train_acc": round(float(ann_hist.history["accuracy"][-1]), 4),
        "final_val_acc": round(float(ann_hist.history["val_accuracy"][-1]), 4),
        "architecture_summary": capture_summary(ann_model),
    }
    print(f"[DL ANN] Acc={ann_metrics['accuracy']}, MacroF1={ann_metrics['f1_macro']}, WeightedF1={ann_metrics['f1_weighted']} ({ann_train_sec}s)")
    ann_model.save(MODELS_DIR / "ann_classifier.keras")
    plot_history(ann_hist, "Feedforward ANN", out_fig_dir / "01_ann_training_curves.png")

    # --- Model 2: Neural Text Classifier (TextVectorization + Embedding + GlobalAveragePooling1D) ---
    # Chosen over LSTM because NYC 311 descriptors average 2.31 words (short phrases, not long sequences).
    X_train_txt = X_train_df["combined_text"].astype(str).values
    X_test_txt = X_test_df["combined_text"].astype(str).values

    vec_layer = layers.TextVectorization(max_tokens=3000, output_sequence_length=16)
    vec_layer.adapt(X_train_txt)

    txt_model = keras.Sequential([
        layers.Input(shape=(1,), dtype=tf.string),
        vec_layer,
        layers.Embedding(input_dim=3000, output_dim=32),
        layers.GlobalAveragePooling1D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.30),
        layers.Dense(num_classes, activation="softmax"),
    ], name="CivicPulse_Neural_Text_Classifier")

    txt_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    t0 = time.time()
    txt_hist = txt_model.fit(
        X_train_txt, y_train,
        validation_split=0.15,
        epochs=15,
        batch_size=256,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)],
        verbose=1,
    )
    txt_train_sec = round(time.time() - t0, 2)
    txt_preds = np.argmax(txt_model.predict(X_test_txt, batch_size=512, verbose=0), axis=1)

    txt_metrics = {
        "model": "Neural Text Classifier (Embedding + GAP1D)",
        "accuracy": round(float(accuracy_score(y_test, txt_preds)), 4),
        "f1_weighted": round(float(f1_score(y_test, txt_preds, average="weighted", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_test, txt_preds, average="macro", zero_division=0)), 4),
        "epochs_trained": len(txt_hist.history["loss"]),
        "train_seconds": txt_train_sec,
        "final_train_acc": round(float(txt_hist.history["accuracy"][-1]), 4),
        "final_val_acc": round(float(txt_hist.history["val_accuracy"][-1]), 4),
        "architecture_summary": capture_summary(txt_model),
        "lstm_justification_note": "Embedding + GlobalAveragePooling1D selected over LSTM because complaint descriptors average 2.31 words; sequential recurrence adds latency without sequence-length benefit.",
    }
    print(f"[DL Text] Acc={txt_metrics['accuracy']}, MacroF1={txt_metrics['f1_macro']}, WeightedF1={txt_metrics['f1_weighted']} ({txt_train_sec}s)")
    txt_model.save(MODELS_DIR / "neural_text_classifier.keras")
    plot_history(txt_hist, "Neural Text Classifier", out_fig_dir / "02_neural_text_training_curves.png")

    # Save Deep Learning JSON & Traditional ML vs DL comparison chart
    dl_summary = {
        "ann": ann_metrics,
        "neural_text": txt_metrics,
    }
    (EVAL_DIR / "deep_learning_results.json").write_text(
        json.dumps(dl_summary, indent=2), encoding="utf-8"
    )

    # Compare against Supervised ML if available
    sup_path = EVAL_DIR / "supervised_ml_results.json"
    if sup_path.exists():
        sup_data = json.loads(sup_path.read_text(encoding="utf-8"))
        rows = [
            {"model": m["model"], "accuracy": m["accuracy"], "f1_macro": m["f1_macro"]}
            for m in sup_data["classification"]["models"]
        ]
        rows.append({"model": ann_metrics["model"], "accuracy": ann_metrics["accuracy"], "f1_macro": ann_metrics["f1_macro"]})
        rows.append({"model": txt_metrics["model"], "accuracy": txt_metrics["accuracy"], "f1_macro": txt_metrics["f1_macro"]})
        comp_df = pd.DataFrame(rows)

        fig, ax = plt.subplots(figsize=(11, 5.2))
        x = np.arange(len(comp_df))
        w = 0.35
        ax.bar(x - w / 2, comp_df["accuracy"], width=w, label="Accuracy", color=PALETTE_PRIMARY)
        ax.bar(x + w / 2, comp_df["f1_macro"], width=w, label="Macro F1", color=PALETTE_ACCENT)
        ax.set_xticks(x)
        ax.set_xticklabels(comp_df["model"], rotation=22, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_title("Traditional ML vs. Deep Learning Comparison (Held-out Test Set)", fontweight="bold", color=PALETTE_DARK)
        ax.legend()
        plt.tight_layout()
        plt.savefig(out_fig_dir / "03_ml_vs_dl_comparison.png", dpi=300)
        plt.close()

    print("Phase 6 Deep Learning complete.")


if __name__ == "__main__":
    run_deep_learning()
