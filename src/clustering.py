"""Member 3 – Accident Pattern Clustering (K-Means + DBSCAN comparison)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CLEANED_PARQUET_PATH,
    CLUSTERING_MODEL_PATH,
    METRICS_DIR,
    PREDICTIONS_DIR,
    ensure_directories,
)

CLUSTER_NUMERIC_FEATURES = ["latitude", "longitude", "speed_limit_clean", "hour"]
CLUSTER_CATEGORICAL_FEATURES = [
    "road_type_label",
    "junction_detail_label",
    "weather_label",
    "light_label",
    "road_surface_label",
    "area_type_label",
]


def _build_cluster_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), num_cols),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), cat_cols),
        ],
        remainder="drop",
    )


def _derive_cluster_name(row: dict[str, Any], cluster_id: int) -> str:
    """Generate an honest, distinct, data-driven cluster name from dominant observed profile."""
    area = str(row.get("top_area", "")).split()[0]
    speed = row.get("mean_speed_limit")
    hr = row.get("mean_hour")
    lat = row.get("mean_lat")
    region = str(row.get("top_region", ""))

    speed_tag = f"{int(round(speed / 10) * 10)} mph" if speed and not np.isnan(speed) else "Mixed"
    if hr is None or np.isnan(hr):
        time_tag = "All-day"
    elif hr < 11.0:
        time_tag = "Morning"
    elif hr < 14.5:
        time_tag = "Midday"
    elif hr < 16.2:
        time_tag = "Afternoon"
    elif hr < 20.0:
        time_tag = "Peak Evening"
    else:
        time_tag = "Night"

    if "Scotland" in region or (lat is not None and lat >= 55.0):
        geo_tag = "Scotland"
    elif lat is not None and lat >= 52.8:
        geo_tag = "Midlands/North"
    elif "Metropolitan" in region or (lat is not None and lat < 51.75):
        geo_tag = "London/SE"
    else:
        geo_tag = "South/Central"

    return f"C{cluster_id}: {area} · {speed_tag} · {time_tag} · {geo_tag}"


def run_clustering_pipeline(
    sample_size: int = 30_000,
    k_range: tuple[int, ...] = (4, 5, 6),
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Cluster historical collision observations on spatial + road + weather + lighting features.
    Selects K using Silhouette Score (sampled cleanly) and compares against DBSCAN.
    """
    ensure_directories()
    df = pd.read_parquet(CLEANED_PARQUET_PATH)
    valid = df[df["valid_coords"]].copy() if "valid_coords" in df.columns else df.dropna(subset=["latitude", "longitude"]).copy()

    if len(valid) > sample_size:
        sample_df = valid.sample(n=sample_size, random_state=random_state).reset_index(drop=True)
    else:
        sample_df = valid.reset_index(drop=True)

    num_cols = [c for c in CLUSTER_NUMERIC_FEATURES if c in sample_df.columns]
    cat_cols = [c for c in CLUSTER_CATEGORICAL_FEATURES if c in sample_df.columns]

    X_raw = sample_df[num_cols + cat_cols].copy()
    for c in cat_cols:
        X_raw[c] = X_raw[c].astype(str)

    preprocessor = _build_cluster_preprocessor(num_cols, cat_cols)
    X_mat = preprocessor.fit_transform(X_raw)

    # Evaluate K-Means candidates
    sil_idx = np.random.default_rng(random_state).choice(
        len(X_mat), size=min(8000, len(X_mat)), replace=False
    )
    k_eval_rows = []
    best_k = k_range[0]
    best_sil = -1.0
    best_km = None
    best_labels = None

    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X_mat)
        sil = float(silhouette_score(X_mat[sil_idx], labels[sil_idx]))
        db = float(davies_bouldin_score(X_mat[sil_idx], labels[sil_idx]))
        k_eval_rows.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 1),
                "silhouette_score": round(sil, 4),
                "davies_bouldin_index": round(db, 4),
            }
        )
        if sil > best_sil:
            best_sil = sil
            best_k = k
            best_km = km
            best_labels = labels

    assert best_km is not None and best_labels is not None
    sample_df["cluster"] = best_labels

    # Optional DBSCAN comparison on spatial + scaled speed/hour subset (for meaningful density metric)
    db_n = min(10_000, len(X_mat))
    db_idx = np.random.default_rng(random_state).choice(len(X_mat), size=db_n, replace=False)
    # Use core numeric features for DBSCAN so curse of dimensionality doesn't turn all points into noise
    num_only_mat = StandardScaler().fit_transform(
        SimpleImputer(strategy="median").fit_transform(sample_df[num_cols].iloc[db_idx])
    )
    dbscan = DBSCAN(eps=0.55, min_samples=25, n_jobs=-1)
    db_labels = dbscan.fit_predict(num_only_mat)
    unique_db = sorted(set(db_labels) - {-1})
    db_noise = int((db_labels == -1).sum())
    db_sil = None
    db_dbi = None
    if len(unique_db) >= 2:
        non_noise = db_labels != -1
        if non_noise.sum() > 50:
            db_sil = round(float(silhouette_score(num_only_mat[non_noise], db_labels[non_noise])), 4)
            db_dbi = round(float(davies_bouldin_score(num_only_mat[non_noise], db_labels[non_noise])), 4)

    # Dynamic cluster profile table & honest names
    profiles = []
    cluster_names: dict[int, str] = {}
    for cid in sorted(sample_df["cluster"].unique()):
        sub = sample_df[sample_df["cluster"] == cid]
        n_c = int(len(sub))
        sev_vc = sub["severity_label"].astype(str).value_counts(normalize=True) * 100
        prof = {
            "cluster_id": int(cid),
            "size": n_c,
            "share_pct": round(n_c / len(sample_df) * 100, 2),
            "mean_lat": round(float(sub["latitude"].mean()), 4),
            "mean_lon": round(float(sub["longitude"].mean()), 4),
            "mean_speed_limit": round(float(sub["speed_limit_clean"].mean()), 1),
            "mean_hour": round(float(sub["hour"].mean()), 1),
            "top_area": str(sub["area_type_label"].astype(str).mode().iloc[0]),
            "top_road_type": str(sub["road_type_label"].astype(str).mode().iloc[0]),
            "top_junction": str(sub["junction_detail_label"].astype(str).mode().iloc[0]),
            "top_weather": str(sub["weather_label"].astype(str).mode().iloc[0]),
            "top_light": str(sub["light_label"].astype(str).mode().iloc[0]),
            "top_surface": str(sub["road_surface_label"].astype(str).mode().iloc[0]),
            "top_region": str(sub["region_label"].astype(str).mode().iloc[0]),
            "fatal_pct": round(float(sev_vc.get("Fatal", 0.0)), 2),
            "serious_pct": round(float(sev_vc.get("Serious", 0.0)), 2),
            "slight_pct": round(float(sev_vc.get("Slight", 0.0)), 2),
        }
        cname = _derive_cluster_name(prof, int(cid))
        prof["cluster_name"] = cname
        cluster_names[int(cid)] = cname
        profiles.append(prof)

    sample_df["cluster_name"] = sample_df["cluster"].map(cluster_names)

    # Save clustered sample for fast interactive Streamlit map & drilldown
    keep_cols = [
        c for c in [
            "collision_index", "collision_year", "latitude", "longitude",
            "severity_label", "road_type_label", "speed_limit_clean", "speed_limit_label",
            "junction_detail_label", "weather_label", "light_label", "road_surface_label",
            "area_type_label", "region_label", "hour", "day_name",
            "cluster", "cluster_name",
        ]
        if c in sample_df.columns
    ]
    sample_df[keep_cols].to_parquet(
        PREDICTIONS_DIR / "clustered_observations.parquet", index=False, compression="snappy"
    )

    bundle = {
        "algorithm": "K-Means",
        "best_k": int(best_k),
        "model": best_km,
        "preprocessor": preprocessor,
        "numeric_features": num_cols,
        "categorical_features": cat_cols,
        "cluster_names": cluster_names,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(bundle, CLUSTERING_MODEL_PATH)

    metrics_payload = {
        "algorithm": "K-Means",
        "observations_analysed": int(len(sample_df)),
        "total_valid_coord_records": int(len(valid)),
        "features_used": num_cols + cat_cols,
        "best_k": int(best_k),
        "silhouette_score": round(best_sil, 4),
        "davies_bouldin_index": round(
            next(r["davies_bouldin_index"] for r in k_eval_rows if r["k"] == best_k), 4
        ),
        "k_comparison": k_eval_rows,
        "dbscan_comparison": {
            "sample_size": int(db_n),
            "features_used": num_cols,
            "eps": 0.55,
            "min_samples": 25,
            "n_clusters": int(len(unique_db)),
            "noise_points": db_noise,
            "noise_pct": round(db_noise / db_n * 100, 2),
            "silhouette_score_non_noise": db_sil,
            "davies_bouldin_non_noise": db_dbi,
        },
        "cluster_profiles": profiles,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "interpretation_note": (
            "Clusters group similar historical collision observations across geography, road layout, "
            "speed limit, time, weather, lighting, and surface conditions. They are NOT guaranteed "
            "future accident hotspots and do not adjust for traffic exposure."
        ),
    }
    with open(METRICS_DIR / "clustering_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return metrics_payload


if __name__ == "__main__":
    res = run_clustering_pipeline()
    print(
        f"Clustering completed. Best K={res['best_k']}, "
        f"Silhouette={res['silhouette_score']}, "
        f"DBI={res['davies_bouldin_index']}"
    )
    print("  DBSCAN comparison:", res["dbscan_comparison"])
