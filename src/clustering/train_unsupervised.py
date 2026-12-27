"""
Phase 4: Unsupervised Machine Learning — Urban Hotspot Clustering,
Anomaly Detection, and PCA Dimensionality Reduction for CivicPulse AI.
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import EVAL_DIR, MODELS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED, SCREENSHOTS_DIR  # noqa: E402
from src import set_global_seed  # noqa: E402

PALETTE_PRIMARY = "#0F766E"
PALETTE_ACCENT = "#D97706"
PALETTE_DARK = "#1E293B"
sns.set_theme(style="whitegrid", font_scale=1.0)


def run_unsupervised() -> None:
    set_global_seed(RANDOM_SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_fig_dir = SCREENSHOTS_DIR / "unsupervised_ml"
    out_fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(PROCESSED_DATA_DIR / "nyc_311_cleaned.parquet")
    geo_df = df.dropna(subset=["latitude", "longitude"]).copy()
    coords = geo_df[["latitude", "longitude"]].values

    # Subsample for silhouette & DBSCAN to stay well within 16 GB RAM & fast CPU runtime
    rng = np.random.RandomState(RANDOM_SEED)
    sample_idx = rng.choice(len(coords), size=min(12_000, len(coords)), replace=False)
    coords_sample = coords[sample_idx]

    scaler = StandardScaler()
    coords_scaled = scaler.fit_transform(coords)
    coords_sample_scaled = scaler.transform(coords_sample)

    # 1. K-Means Elbow & Silhouette Analysis (k = 2..10)
    k_values = list(range(2, 11))
    inertias = []
    silhouettes = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_SEED)
        km.fit(coords_scaled)
        inertias.append(float(km.inertia_))
        sample_labels = km.predict(coords_sample_scaled)
        sil = float(silhouette_score(coords_sample_scaled, sample_labels))
        silhouettes.append(sil)
        print(f"[K-Means] k={k}: inertia={km.inertia_:.1f}, silhouette={sil:.4f}")

    best_k_idx = int(np.argmax(silhouettes))
    best_k = k_values[best_k_idx]
    final_km = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_SEED).fit(coords_scaled)
    joblib.dump({"scaler": scaler, "kmeans": final_km}, MODELS_DIR / "kmeans_hotspots.joblib", compress=3)

    # Plot Elbow + Silhouette
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(k_values, inertias, marker="o", color=PALETTE_PRIMARY, linewidth=2)
    axes[0].set_title("K-Means Elbow Method (Spatial Coordinates)", fontweight="bold", color=PALETTE_DARK)
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia")

    axes[1].plot(k_values, silhouettes, marker="s", color=PALETTE_ACCENT, linewidth=2)
    axes[1].axvline(best_k, color=PALETTE_DARK, linestyle="--", label=f"Best k={best_k}")
    axes[1].set_title("K-Means Silhouette Score vs. k", fontweight="bold", color=PALETTE_DARK)
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(out_fig_dir / "01_kmeans_elbow_and_silhouette.png", dpi=300)
    plt.close()

    # 2. DBSCAN Spatial Hotspot Clustering (Haversine metric on 12k sample)
    coords_rad = np.radians(coords_sample)
    eps_km = 0.5
    eps_rad = eps_km / 6371.0
    dbscan = DBSCAN(eps=eps_rad, min_samples=25, metric="haversine")
    db_labels = dbscan.fit_predict(coords_rad)
    n_db_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)
    noise_pct = round(float((db_labels == -1).mean() * 100), 2)
    print(f"[DBSCAN] eps={eps_km}km, min_samples=25 -> clusters={n_db_clusters}, noise={noise_pct}%")

    # Spatial Cluster Plot (K-Means vs DBSCAN)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    km_sample_labels = final_km.predict(coords_sample_scaled)
    axes[0].scatter(coords_sample[:, 1], coords_sample[:, 0], c=km_sample_labels, cmap="tab10", s=5, alpha=0.6)
    axes[0].set_title(f"K-Means Spatial Clusters (k={best_k})", fontweight="bold", color=PALETTE_DARK)
    axes[0].set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")

    non_noise = db_labels != -1
    axes[1].scatter(coords_sample[~non_noise, 1], coords_sample[~non_noise, 0], c="#CBD5E1", s=4, alpha=0.35, label="Noise")
    axes[1].scatter(coords_sample[non_noise, 1], coords_sample[non_noise, 0], c=db_labels[non_noise], cmap="tab20", s=6, alpha=0.75, label="Dense Hotspots")
    axes[1].set_title(f"DBSCAN Hotspots (eps=0.5km, {n_db_clusters} clusters)", fontweight="bold", color=PALETTE_DARK)
    axes[1].set_xlabel("Longitude")
    axes[1].set_ylabel("Latitude")
    axes[1].legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(out_fig_dir / "02_spatial_hotspot_clusters.png", dpi=300)
    plt.close()

    # 3. Anomaly Detection (Isolation Forest on Borough-Date Aggregated Profiles)
    df["created_day"] = pd.to_datetime(df["created_date"]).dt.date
    daily_borough = (
        df[df["borough"] != "Unspecified"]
        .groupby(["created_day", "borough"])
        .agg(
            complaint_count=("unique_key", "count"),
            unique_categories=("complaint_type", "nunique"),
            median_res_hours=("resolution_hours", "median"),
            weekend_share=("is_weekend", "mean"),
        )
        .reset_index()
    )
    daily_borough["median_res_hours"] = daily_borough["median_res_hours"].fillna(
        daily_borough["median_res_hours"].median()
    )

    anom_features = ["complaint_count", "unique_categories", "median_res_hours", "weekend_share"]
    anom_scaler = StandardScaler()
    X_anom = anom_scaler.fit_transform(daily_borough[anom_features])
    iso = IsolationForest(contamination=0.05, random_state=RANDOM_SEED)
    daily_borough["anomaly_flag"] = iso.fit_predict(X_anom)  # -1 = anomaly
    daily_borough["anomaly_score"] = iso.decision_function(X_anom)
    joblib.dump({"scaler": anom_scaler, "model": iso, "features": anom_features}, MODELS_DIR / "anomaly_detector.joblib", compress=3)

    n_anomalies = int((daily_borough["anomaly_flag"] == -1).sum())
    print(f"[Isolation Forest] Flagged {n_anomalies} anomalous borough-day profiles out of {len(daily_borough)}")

    # 4. PCA Dimensionality Reduction on Borough-Day Feature Matrix
    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    X_pca = pca.fit_transform(X_anom)
    daily_borough["pc1"] = X_pca[:, 0]
    daily_borough["pc2"] = X_pca[:, 1]
    evr = [round(float(x), 4) for x in pca.explained_variance_ratio_]
    print(f"[PCA] Explained variance ratio (2 components): {evr} (total={sum(evr):.4f})")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    normal_mask = daily_borough["anomaly_flag"] == 1
    axes[0].scatter(daily_borough.loc[normal_mask, "pc1"], daily_borough.loc[normal_mask, "pc2"], c=PALETTE_PRIMARY, alpha=0.65, s=30, label="Normal")
    axes[0].scatter(daily_borough.loc[~normal_mask, "pc1"], daily_borough.loc[~normal_mask, "pc2"], c=PALETTE_ACCENT, marker="X", s=70, label="Anomaly Signal")
    axes[0].set_title(f"PCA Projection of Borough-Day Profiles (Var={sum(evr)*100:.1f}%)", fontweight="bold", color=PALETTE_DARK)
    axes[0].set_xlabel(f"PC1 ({evr[0]*100:.1f}% var)")
    axes[0].set_ylabel(f"PC2 ({evr[1]*100:.1f}% var)")
    axes[0].legend()

    for b_name, grp in daily_borough.groupby("borough"):
        axes[1].plot(pd.to_datetime(grp["created_day"]), grp["complaint_count"], marker="o", markersize=3, label=b_name, alpha=0.8)
    anom_pts = daily_borough[~normal_mask]
    axes[1].scatter(pd.to_datetime(anom_pts["created_day"]), anom_pts["complaint_count"], color="red", s=55, zorder=5, label="Isolation Forest Flag")
    axes[1].set_title("Borough-Day Volume & Anomaly Signals", fontweight="bold", color=PALETTE_DARK)
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Daily Sampled Complaints")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_fig_dir / "03_pca_and_anomaly_detection.png", dpi=300)
    plt.close()

    # Save top anomalies & summary JSON
    top_anomalies = (
        daily_borough[daily_borough["anomaly_flag"] == -1]
        .sort_values("anomaly_score")
        .head(15)
        .assign(created_day=lambda d: d["created_day"].astype(str))
        [["created_day", "borough", "complaint_count", "unique_categories", "median_res_hours", "anomaly_score"]]
        .to_dict(orient="records")
    )

    summary = {
        "kmeans": {
            "k_values": k_values,
            "inertias": [round(x, 2) for x in inertias],
            "silhouettes": [round(x, 4) for x in silhouettes],
            "best_k": best_k,
            "best_silhouette": round(silhouettes[best_k_idx], 4),
        },
        "dbscan": {
            "sample_size": int(len(coords_sample)),
            "eps_km": eps_km,
            "min_samples": 25,
            "clusters_found": n_db_clusters,
            "noise_pct": noise_pct,
        },
        "isolation_forest": {
            "profiles_evaluated": int(len(daily_borough)),
            "anomalies_flagged": n_anomalies,
            "contamination": 0.05,
            "top_anomalies": top_anomalies,
        },
        "pca": {
            "explained_variance_ratio": evr,
            "cumulative_variance_2d": round(sum(evr), 4),
        },
    }
    (EVAL_DIR / "unsupervised_ml_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("Phase 4 Unsupervised ML complete.")


if __name__ == "__main__":
    run_unsupervised()
