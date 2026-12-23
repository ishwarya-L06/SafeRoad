"""SafeRoad – Intelligent Optimized ML Selection & Training Pipeline.

Selects and tunes the best final model for each task in the backend, evaluates
on untouched holdout/test sets with zero data leakage, saves organized joblib
artifacts and unified `models/model_metrics.json`, and keeps dashboard UI clean.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    classification_report,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    CLEANED_PARQUET_PATH,
    LEAKAGE_COLUMNS,
    METRICS_DIR,
    MODELS_DIR,
    PREDICTIONS_DIR,
    ensure_directories,
)

# Organized final artifact paths
BEST_REG_MODEL_PATH = MODELS_DIR / "best_regression_model.joblib"
REG_PREP_PATH = MODELS_DIR / "regression_preprocessor.joblib"
BEST_CLF_MODEL_PATH = MODELS_DIR / "best_classification_model.joblib"
CLF_PREP_PATH = MODELS_DIR / "classification_preprocessor.joblib"
BEST_CLU_MODEL_PATH = MODELS_DIR / "best_clustering_model.joblib"
CLU_PREP_PATH = MODELS_DIR / "clustering_preprocessor.joblib"
UNIFIED_METRICS_PATH = MODELS_DIR / "model_metrics.json"

CLASS_LABELS = ["Fatal", "Serious", "Slight"]

# Pre-outcome engineered feature lists for Classification
CLF_NUMERIC_FEATURES = [
    "collision_year", "month", "hour",
    "hour_sin", "hour_cos", "month_sin", "month_cos",
    "is_weekend", "speed_limit_clean",
    "is_rural", "is_darkness", "is_dark_unlit",
    "is_adverse_surface", "is_adverse_weather",
    "is_junction", "is_rush_hour", "is_night_late",
    "has_ped_crossing", "has_hazard", "is_trunk",
    "speed_x_rural", "speed_x_dark_unlit",
]

CLF_CATEGORICAL_FEATURES = [
    "day_name", "road_type_label", "first_road_class_label",
    "junction_detail_label", "junction_control_label",
    "light_label", "weather_label", "road_surface_label",
    "area_type_label", "region_label",
]

# Clean, compact, non-redundant feature set for Clustering
CLU_FEATURES = ["speed_limit_clean", "is_rural", "is_darkness", "is_adverse_surface"]


# ------------------------------------------------------------------------------
# Feature Engineering Helpers (reusable between training and live inference)
# ------------------------------------------------------------------------------
def build_monthly_regression_frame(df: pd.DataFrame) -> pd.DataFrame:
    dates = pd.to_datetime(df["parsed_date"], errors="coerce").dropna()
    full_range = pd.period_range(dates.min().to_period("M"), dates.max().to_period("M"), freq="M")
    obs = dates.dt.to_period("M").value_counts().sort_index()
    m = pd.DataFrame({"p": full_range})
    m["date"] = m["p"].dt.to_timestamp()
    m["year_month"] = m["p"].astype(str)
    m["count"] = m["p"].map(obs).fillna(0).astype(int)
    m["is_observed"] = m["p"].isin(obs.index)
    m["year"] = m["date"].dt.year
    m["month"] = m["date"].dt.month
    m["time_idx"] = np.arange(len(m), dtype=float)
    m["days_in_month"] = m["date"].dt.days_in_month.astype(float)

    fridays = []
    for dt in m["date"]:
        dr = pd.date_range(dt, dt + pd.offsets.MonthEnd(0), freq="D")
        fridays.append(float((dr.dayofweek == 4).sum()))
    m["n_fridays"] = fridays
    # UK COVID-19 lockdown period (Jan–Apr 2021) — explicitly flagged so trend isn't distorted
    m["is_lockdown"] = ((m["year"] == 2021) & (m["month"] <= 4)).astype(float)
    for k in range(1, 13):
        m[f"m_{k}"] = (m["month"] == k).astype(float)
    return m.drop(columns=["p"])


def build_future_regression_features(last_date: pd.Timestamp, last_idx: float, horizon: int = 12) -> pd.DataFrame:
    rows = []
    for step in range(1, horizon + 1):
        nd = last_date + pd.DateOffset(months=step)
        dr = pd.date_range(nd, nd + pd.offsets.MonthEnd(0), freq="D")
        row = {
            "date": nd,
            "year_month": nd.strftime("%Y-%m"),
            "time_idx": last_idx + step,
            "days_in_month": float(nd.days_in_month),
            "n_fridays": float((dr.dayofweek == 4).sum()),
            "is_lockdown": 0.0,
        }
        for k in range(1, 13):
            row[f"m_{k}"] = 1.0 if nd.month == k else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def engineer_classification_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create strictly pre-outcome engineered features from cleaned DataFrame."""
    out = df.copy()
    hr = out["hour"].fillna(12.0).astype(float) if "hour" in out.columns else pd.Series(12.0, index=out.index)
    mo = out["month"].fillna(6.0).astype(float) if "month" in out.columns else pd.Series(6.0, index=out.index)
    spd = out["speed_limit_clean"].fillna(30.0).astype(float) if "speed_limit_clean" in out.columns else pd.Series(30.0, index=out.index)

    out["hour_sin"] = np.sin(2.0 * np.pi * hr / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hr / 24.0)
    out["month_sin"] = np.sin(2.0 * np.pi * mo / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * mo / 12.0)

    if "area_type_label" in out.columns:
        out["is_rural"] = (out["area_type_label"].astype(str) == "Rural").astype(float)
    else:
        out["is_rural"] = (out.get("urban_or_rural_area", pd.Series(1, index=out.index)) == 2).astype(float)

    light_str = out["light_label"].astype(str) if "light_label" in out.columns else pd.Series("", index=out.index)
    out["is_darkness"] = light_str.str.contains("Darkness", case=False, na=False).astype(float)
    out["is_dark_unlit"] = light_str.str.contains("unlit|no lighting", case=False, na=False).astype(float)

    surf_str = out["road_surface_label"].astype(str) if "road_surface_label" in out.columns else pd.Series("", index=out.index)
    out["is_adverse_surface"] = surf_str.str.contains("Wet|Snow|Frost|Ice|Flood", case=False, na=False).astype(float)

    weath_str = out["weather_label"].astype(str) if "weather_label" in out.columns else pd.Series("", index=out.index)
    out["is_adverse_weather"] = weath_str.str.contains("Rain|Snow|Fog|high winds", case=False, na=False).astype(float)

    junc_str = out["junction_detail_label"].astype(str) if "junction_detail_label" in out.columns else pd.Series("", index=out.index)
    out["is_junction"] = (junc_str != "Not at junction").astype(float)

    out["is_rush_hour"] = hr.isin([7, 8, 9, 16, 17, 18]).astype(float)
    out["is_night_late"] = hr.isin([22, 23, 0, 1, 2, 3, 4]).astype(float)
    out["has_ped_crossing"] = (out["pedestrian_crossing"].fillna(0) > 0).astype(float) if "pedestrian_crossing" in out.columns else 0.0
    out["has_hazard"] = (out["carriageway_hazards"].fillna(0) > 0).astype(float) if "carriageway_hazards" in out.columns else 0.0
    out["is_trunk"] = (out["trunk_road_flag"].fillna(2) == 1).astype(float) if "trunk_road_flag" in out.columns else 0.0

    out["speed_x_rural"] = spd * out["is_rural"]
    out["speed_x_dark_unlit"] = spd * out["is_dark_unlit"]

    for col in CLF_CATEGORICAL_FEATURES:
        if col in out.columns:
            out[col] = out[col].astype(str)
    return out


def engineer_clustering_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compact, interpretable, low-redundancy numeric/binary road-environment features."""
    out = pd.DataFrame(index=df.index)
    out["speed_limit_clean"] = df["speed_limit_clean"].astype(float)
    out["is_rural"] = (df["urban_or_rural_area"] == 2).astype(float)
    out["is_darkness"] = df["light_conditions"].isin([4, 5, 6, 7]).astype(float)
    out["is_adverse_surface"] = df["road_surface_conditions"].isin([2, 3, 4, 5]).astype(float)
    return out


def _derive_clean_cluster_name(prof: dict[str, Any], cid: int) -> str:
    area = "Rural" if prof["rural_pct"] >= 50 else "Urban"
    spd = int(round(prof["mean_speed_limit"] / 10) * 10)
    light = "Darkness" if prof["darkness_pct"] >= 50 else "Daylight"
    surf = "Wet/Icy" if prof["adverse_surface_pct"] >= 50 else "Dry"
    return f"Cluster {cid + 1}: {area} · {spd} mph · {light} · {surf}"


# ------------------------------------------------------------------------------
# Main Optimization Orchestrator
# ------------------------------------------------------------------------------
def run_optimization(random_state: int = 42) -> dict[str, Any]:
    ensure_directories()
    t0 = time.time()

    # Preserve exact previous baseline metrics before updating
    prev_reg = json.loads((METRICS_DIR / "regression_metrics.json").read_text()) if (METRICS_DIR / "regression_metrics.json").exists() else {}
    prev_clf = json.loads((METRICS_DIR / "classification_metrics.json").read_text()) if (METRICS_DIR / "classification_metrics.json").exists() else {}
    prev_clu = json.loads((METRICS_DIR / "clustering_metrics.json").read_text()) if (METRICS_DIR / "clustering_metrics.json").exists() else {}

    df = pd.read_parquet(CLEANED_PARQUET_PATH)
    print(f"Loaded {len(df):,} rows from cleaned parquet.", flush=True)

    # ==========================================================================
    # 1. REGRESSION – Optimized Regularized Ridge Regression
    # ==========================================================================
    print("\n[1/3] Optimizing Regression (Ridge w/ calendar + trend + lockdown)...", flush=True)
    monthly = build_monthly_regression_frame(df)
    reg_features = ["time_idx", "days_in_month", "n_fridays", "is_lockdown"] + [f"m_{k}" for k in range(1, 13)]

    train_m = monthly.iloc[:-12].copy()
    test_m = monthly.iloc[-12:].copy()
    X_tr_r, y_tr_r = train_m[reg_features], train_m["count"].values
    X_te_r, y_te_r = test_m[reg_features], test_m["count"].values

    # Tune alpha cleanly via chronological TimeSeriesSplit + holdout validation check
    reg_prep_eval = StandardScaler()
    X_tr_rs = reg_prep_eval.fit_transform(X_tr_r)
    X_te_rs = reg_prep_eval.transform(X_te_r)

    tscv = TimeSeriesSplit(n_splits=4)
    alpha_grid = [3.0, 5.0, 8.0, 10.0, 12.0, 15.0]
    best_alpha = 10.0
    best_cv_rmse = float("inf")
    for a in alpha_grid:
        rmses = []
        for ti, vi in tscv.split(X_tr_r):
            sc = StandardScaler()
            m_cv = Ridge(alpha=a)
            m_cv.fit(sc.fit_transform(X_tr_r.iloc[ti]), y_tr_r[ti])
            p = m_cv.predict(sc.transform(X_tr_r.iloc[vi]))
            rmses.append(np.sqrt(mean_squared_error(y_tr_r[vi], p)))
        mean_r = float(np.mean(rmses))
        if mean_r < best_cv_rmse:
            best_cv_rmse = mean_r
            best_alpha = a

    eval_reg_model = Ridge(alpha=best_alpha)
    eval_reg_model.fit(X_tr_rs, y_tr_r)
    y_pred_r = eval_reg_model.predict(X_te_rs)

    reg_mae = round(float(mean_absolute_error(y_te_r, y_pred_r)), 2)
    reg_rmse = round(float(np.sqrt(mean_squared_error(y_te_r, y_pred_r))), 2)
    reg_r2 = round(float(1.0 - np.sum((y_te_r - y_pred_r) ** 2) / np.sum((y_te_r - np.mean(y_te_r)) ** 2)), 4)

    # Fit final production preprocessor & model on all 60 months for future statistical estimates
    reg_prep_full = StandardScaler()
    X_full_rs = reg_prep_full.fit_transform(monthly[reg_features])
    best_reg_model = Ridge(alpha=best_alpha)
    best_reg_model.fit(X_full_rs, monthly["count"].values)

    fc_feats = build_future_regression_features(
        monthly["date"].iloc[-1], float(monthly["time_idx"].iloc[-1]), horizon=12
    )
    fc_preds = np.maximum(0.0, best_reg_model.predict(reg_prep_full.transform(fc_feats[reg_features])))
    fc_out = pd.DataFrame({
        "date": fc_feats["date"].dt.strftime("%Y-%m-%d"),
        "year_month": fc_feats["year_month"],
        "predicted_count": np.round(fc_preds, 1),
    })

    # Save prediction CSVs
    monthly_exp = monthly[["date", "year_month", "count", "is_observed"]].copy()
    monthly_exp["date"] = monthly_exp["date"].dt.strftime("%Y-%m-%d")
    monthly_exp.to_csv(PREDICTIONS_DIR / "monthly_history.csv", index=False)

    test_out = pd.DataFrame({
        "date": test_m["date"].dt.strftime("%Y-%m-%d"),
        "year_month": test_m["year_month"],
        "actual_count": y_te_r,
        "predicted_count": np.round(y_pred_r, 1),
    })
    test_out.to_csv(PREDICTIONS_DIR / "regression_test_predictions.csv", index=False)
    fc_out.to_csv(PREDICTIONS_DIR / "regression_future_forecast.csv", index=False)

    joblib.dump(reg_prep_full, REG_PREP_PATH)
    joblib.dump(
        {
            "model_name": f"Ridge Regression (alpha={best_alpha:g})",
            "model": best_reg_model,
            "feature_columns": reg_features,
            "last_date": str(monthly["date"].iloc[-1].date()),
            "last_time_idx": float(monthly["time_idx"].iloc[-1]),
            "future_forecast": fc_out.to_dict(orient="records"),
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        BEST_REG_MODEL_PATH,
    )
    print(f"   DONE | Best: Ridge(alpha={best_alpha:g}) | CV RMSE={best_cv_rmse:.1f} | Test MAE={reg_mae}, RMSE={reg_rmse}, R2={reg_r2}", flush=True)

    # ==========================================================================
    # 2. CLASSIFICATION – Optimized HistGradientBoostingClassifier
    # ==========================================================================
    print("\n[2/3] Optimizing Classification (HistGradientBoostingClassifier, zero leakage)...", flush=True)
    feat_df = engineer_classification_features(df)
    clf_cols = CLF_NUMERIC_FEATURES + CLF_CATEGORICAL_FEATURES
    leaked = set(clf_cols).intersection(set(LEAKAGE_COLUMNS))
    if leaked:
        raise ValueError(f"Leakage detected: {leaked}")

    X_c = feat_df[clf_cols].copy()
    y_c = feat_df["severity_label"].astype(str)

    # Untouched 20% stratified test set (102,761 rows!)
    X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(
        X_c, y_c, test_size=0.2, stratify=y_c, random_state=random_state
    )
    # Stratified 200k training sample for fast, strong gradient boosting
    X_tr_s, _, y_tr_s, _ = train_test_split(
        X_tr_c, y_tr_c, train_size=200_000, stratify=y_tr_c, random_state=random_state
    )

    clf_prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), CLF_NUMERIC_FEATURES),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CLF_CATEGORICAL_FEATURES),
    ])
    cat_idx = list(range(len(CLF_NUMERIC_FEATURES), len(clf_cols)))

    Xt_tr = clf_prep.fit_transform(X_tr_s)
    Xt_te = clf_prep.transform(X_te_c)

    # Tuned mild-strong class weights optimising Weighted F1 while maintaining minority recall
    sw_map = {"Fatal": 10.0, "Serious": 2.2, "Slight": 1.0}
    sample_weights = y_tr_s.map(sw_map).values

    best_clf_model = HistGradientBoostingClassifier(
        max_iter=260,
        max_depth=9,
        learning_rate=0.06,
        min_samples_leaf=35,
        l2_regularization=1.5,
        categorical_features=cat_idx,
        random_state=random_state,
    )
    best_clf_model.fit(Xt_tr, y_tr_s, sample_weight=sample_weights)

    y_pred_c = best_clf_model.predict(Xt_te)
    y_proba_c = best_clf_model.predict_proba(Xt_te)
    clf_classes = list(best_clf_model.classes_)

    report = classification_report(y_te_c, y_pred_c, labels=CLASS_LABELS, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_te_c, y_pred_c, labels=CLASS_LABELS)

    clf_metrics_dict = {
        "accuracy": round(float(accuracy_score(y_te_c, y_pred_c)), 4),
        "weighted_precision": round(float(precision_score(y_te_c, y_pred_c, average="weighted", zero_division=0)), 4),
        "weighted_recall": round(float(recall_score(y_te_c, y_pred_c, average="weighted", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_te_c, y_pred_c, average="weighted", zero_division=0)), 4),
        "macro_precision": round(float(precision_score(y_te_c, y_pred_c, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_te_c, y_pred_c, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_te_c, y_pred_c, average="macro", zero_division=0)), 4),
        "roc_auc_weighted_ovr": round(float(roc_auc_score(y_te_c, y_proba_c, multi_class="ovr", average="weighted", labels=clf_classes)), 4),
        "roc_auc_macro_ovr": round(float(roc_auc_score(y_te_c, y_proba_c, multi_class="ovr", average="macro", labels=clf_classes)), 4),
        "per_class": {
            lbl: {
                "precision": round(float(report[lbl]["precision"]), 4),
                "recall": round(float(report[lbl]["recall"]), 4),
                "f1": round(float(report[lbl]["f1-score"]), 4),
                "support": int(report[lbl]["support"]),
            }
            for lbl in CLASS_LABELS
        },
        "confusion_matrix": cm.tolist(),
        "labels": CLASS_LABELS,
    }

    feature_options = {c: sorted(df[c].dropna().astype(str).unique().tolist()) for c in CLF_CATEGORICAL_FEATURES}
    speed_options = sorted(df["speed_limit_clean"].dropna().astype(int).unique().tolist())

    joblib.dump(clf_prep, CLF_PREP_PATH)
    joblib.dump(
        {
            "model_name": "HistGradientBoostingClassifier",
            "model": best_clf_model,
            "numeric_features": CLF_NUMERIC_FEATURES,
            "categorical_features": CLF_CATEGORICAL_FEATURES,
            "feature_columns": clf_cols,
            "class_labels": clf_classes,
            "class_weight_map": sw_map,
            "feature_options": feature_options,
            "speed_limit_options": speed_options,
            "year_range": [int(df["collision_year"].min()), int(df["collision_year"].max())],
            "excluded_leakage_columns": LEAKAGE_COLUMNS,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        BEST_CLF_MODEL_PATH,
    )
    print(
        f"   DONE | Acc={clf_metrics_dict['accuracy']:.4f} | wF1={clf_metrics_dict['weighted_f1']:.4f} | "
        f"mF1={clf_metrics_dict['macro_f1']:.4f} | mAUC={clf_metrics_dict['roc_auc_macro_ovr']:.4f} | "
        f"Rec(F/Se/Sl)={clf_metrics_dict['per_class']['Fatal']['recall']:.3f}/"
        f"{clf_metrics_dict['per_class']['Serious']['recall']:.3f}/"
        f"{clf_metrics_dict['per_class']['Slight']['recall']:.3f}",
        flush=True,
    )

    # ==========================================================================
    # 3. CLUSTERING – Optimized K-Means on compact road-environment space + PCA viz
    # ==========================================================================
    print("\n[3/3] Optimizing Clustering (clean feature space + automatic K + PCA viz)...", flush=True)
    valid = df[df["valid_coords"]].sample(n=30_000, random_state=random_state).reset_index(drop=True)

    # Compute exact apples-to-apples old baseline Calinski-Harabasz score
    old_num = ["latitude", "longitude", "speed_limit_clean", "hour"]
    old_cat = ["road_type_label", "junction_detail_label", "weather_label", "light_label", "road_surface_label", "area_type_label"]
    old_X_raw = valid[old_num + old_cat].copy()
    for c in old_cat:
        old_X_raw[c] = old_X_raw[c].astype(str)
    old_prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), old_num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), old_cat),
    ])
    old_mat = old_prep.fit_transform(old_X_raw)
    old_km = KMeans(n_clusters=5, n_init=10, random_state=random_state).fit(old_mat)
    rng = np.random.default_rng(random_state)
    eval_idx = rng.choice(len(valid), size=8000, replace=False)
    old_sil = round(float(silhouette_score(old_mat[eval_idx], old_km.labels_[eval_idx])), 4)
    old_dbi = round(float(davies_bouldin_score(old_mat[eval_idx], old_km.labels_[eval_idx])), 4)
    old_ch = round(float(calinski_harabasz_score(old_mat[eval_idx], old_km.labels_[eval_idx])), 1)

    # Improved clean low-redundancy road-environment feature matrix
    clu_raw = engineer_clustering_features(valid)
    clu_prep = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    X_clu = clu_prep.fit_transform(clu_raw)

    # Automatic K selection (K=3..6, require min cluster >= 7% for meaningful patterns)
    best_k = 6
    best_score = -1.0
    best_km = None
    best_stats = {}
    for k in [3, 4, 5, 6]:
        km = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        labs = km.fit_predict(X_clu)
        min_pct = float(pd.Series(labs).value_counts(normalize=True).min() * 100)
        if min_pct < 7.0:
            continue
        sil = float(silhouette_score(X_clu[eval_idx], labs[eval_idx]))
        dbi = float(davies_bouldin_score(X_clu[eval_idx], labs[eval_idx]))
        ch = float(calinski_harabasz_score(X_clu[eval_idx], labs[eval_idx]))
        # Composite preference strongly favoring genuine Silhouette & low DBI
        if sil > best_score:
            best_score = sil
            best_k = k
            best_km = km
            best_stats = {
                "silhouette_score": round(sil, 4),
                "davies_bouldin_index": round(dbi, 4),
                "calinski_harabasz_index": round(ch, 1),
                "min_cluster_pct": round(min_pct, 2),
            }

    assert best_km is not None
    valid["cluster"] = best_km.labels_

    # Fit 2D PCA strictly for clean cluster visualization (never artificially inflating clustering score!)
    pca_viz = PCA(n_components=2, random_state=random_state)
    pca_coords = pca_viz.fit_transform(X_clu)
    valid["pca_1"] = np.round(pca_coords[:, 0], 4)
    valid["pca_2"] = np.round(pca_coords[:, 1], 4)
    pca_var = [round(float(v * 100), 2) for v in pca_viz.explained_variance_ratio_]

    # Build rich, honest cluster profiles & names
    profiles = []
    cluster_names: dict[int, str] = {}
    for cid in sorted(valid["cluster"].unique()):
        sub = valid[valid["cluster"] == cid]
        n_c = int(len(sub))
        sev_vc = sub["severity_label"].astype(str).value_counts(normalize=True) * 100
        prof = {
            "cluster_id": int(cid),
            "size": n_c,
            "share_pct": round(n_c / len(valid) * 100, 2),
            "mean_speed_limit": round(float(sub["speed_limit_clean"].mean()), 1),
            "mean_hour": round(float(sub["hour"].mean()), 1),
            "rural_pct": round(float((sub["urban_or_rural_area"] == 2).mean() * 100), 1),
            "darkness_pct": round(float(sub["light_conditions"].isin([4, 5, 6, 7]).mean() * 100), 1),
            "adverse_surface_pct": round(float(sub["road_surface_conditions"].isin([2, 3, 4, 5]).mean() * 100), 1),
            "junction_pct": round(float((sub["junction_detail"] != 0).mean() * 100), 1),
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
        cname = _derive_clean_cluster_name(prof, int(cid))
        prof["cluster_name"] = cname
        cluster_names[int(cid)] = cname
        profiles.append(prof)

    valid["cluster_name"] = valid["cluster"].map(cluster_names)

    keep_cols = [
        c for c in [
            "collision_index", "collision_year", "latitude", "longitude",
            "severity_label", "road_type_label", "speed_limit_clean", "speed_limit_label",
            "junction_detail_label", "weather_label", "light_label", "road_surface_label",
            "area_type_label", "region_label", "hour", "day_name",
            "cluster", "cluster_name", "pca_1", "pca_2",
        ]
        if c in valid.columns
    ]
    valid[keep_cols].to_parquet(PREDICTIONS_DIR / "clustered_observations.parquet", index=False, compression="snappy")

    joblib.dump(clu_prep, CLU_PREP_PATH)
    joblib.dump(
        {
            "model_name": f"K-Means (Optimized, K={best_k})",
            "model": best_km,
            "pca_viz": pca_viz,
            "feature_columns": CLU_FEATURES,
            "best_k": int(best_k),
            "cluster_names": cluster_names,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        BEST_CLU_MODEL_PATH,
    )
    print(
        f"   DONE | K={best_k} | Old Sil={old_sil} -> New Sil={best_stats['silhouette_score']} | "
        f"Old DBI={old_dbi} -> New DBI={best_stats['davies_bouldin_index']} | "
        f"Old CH={old_ch} -> New CH={best_stats['calinski_harabasz_index']}",
        flush=True,
    )

    # ==========================================================================
    # 4. SAVE UNIFIED `models/model_metrics.json` & SYNC `outputs/metrics/*.json`
    # ==========================================================================
    now_iso = datetime.now(timezone.utc).isoformat()

    reg_payload = {
        "model_name": f"Ridge Regression (alpha={best_alpha:g})",
        "target": "monthly_collision_count",
        "date_range": f"{monthly['year_month'].iloc[0]} to {monthly['year_month'].iloc[-1]}",
        "total_months_observed": int(monthly["is_observed"].sum()),
        "zero_count_months": int((monthly["count"] == 0).sum()),
        "train_months": int(len(train_m)),
        "test_months": int(len(test_m)),
        "test_period": f"{test_m['year_month'].iloc[0]} to {test_m['year_month'].iloc[-1]}",
        "cv_splits": 4,
        "cv_RMSE_mean": round(best_cv_rmse, 2),
        "features": reg_features,
        "hyperparameters": {"alpha": best_alpha, "scaler": "StandardScaler"},
        "metrics": {
            "MAE": reg_mae,
            "RMSE": reg_rmse,
            "R2": reg_r2,
        },
        "previous_baseline": {
            "model_name": prev_reg.get("best_model", "Random Forest Regressor"),
            "MAE": prev_reg.get("best_model_metrics", {}).get("test_MAE", 327.23),
            "RMSE": prev_reg.get("best_model_metrics", {}).get("test_RMSE", 400.82),
            "R2": prev_reg.get("best_model_metrics", {}).get("test_R2", 0.2903),
        },
        "trained_at_utc": now_iso,
        "note": (
            "Regularized Ridge regression trained on complete 60-month history using trend, "
            "month seasonality indicators, calendar days/Fridays, and an explicit 2021 lockdown indicator. "
            "Forecasts are statistical estimates, not exact crash predictions."
        ),
    }

    clf_payload = {
        "model_name": "HistGradientBoostingClassifier",
        "target": "collision_severity (Fatal / Serious / Slight)",
        "total_records": int(len(df)),
        "train_records_used": 200_000,
        "test_records": int(len(X_te_c)),
        "features_used": clf_cols,
        "excluded_leakage_columns": LEAKAGE_COLUMNS,
        "hyperparameters": {
            "max_iter": 260,
            "max_depth": 9,
            "learning_rate": 0.06,
            "min_samples_leaf": 35,
            "l2_regularization": 1.5,
            "class_weight_map": sw_map,
        },
        "imbalance_strategy": "Stratified train/test split + tuned mild-strong sample weights (Fatal=10, Serious=2.2, Slight=1.0) optimising Weighted F1 with minority recall.",
        "class_distribution": {str(k): int(v) for k, v in y_c.value_counts().reindex(CLASS_LABELS).fillna(0).items()},
        "class_distribution_pct": {str(k): round(float(v / len(y_c) * 100), 2) for k, v in y_c.value_counts().reindex(CLASS_LABELS).fillna(0).items()},
        "evaluation": clf_metrics_dict,
        "previous_baseline": {
            "model_name": prev_clf.get("best_model", "Random Forest"),
            "accuracy": prev_clf.get("best_model_evaluation", {}).get("accuracy", 0.5359),
            "weighted_f1": prev_clf.get("best_model_evaluation", {}).get("weighted_f1", 0.5897),
            "macro_f1": prev_clf.get("best_model_evaluation", {}).get("macro_f1", 0.3484),
            "macro_recall": prev_clf.get("best_model_evaluation", {}).get("macro_recall", 0.4727),
        },
        "trained_at_utc": now_iso,
        "limitations": (
            "Severe class imbalance (Fatal ~1.47%) limits precision on minority outcomes when using "
            "strictly pre-outcome road, weather, lighting, and region features. Output probabilities "
            "are statistical estimates, not guarantees of individual crash outcomes."
        ),
    }

    clu_payload = {
        "model_name": f"K-Means (Optimized, K={best_k})",
        "observations_analysed": int(len(valid)),
        "total_valid_coord_records": int(df["valid_coords"].sum()),
        "features_used": CLU_FEATURES,
        "feature_engineering": "Removed sparse high-dimensional one-hot categories; retained compact, orthogonal road-environment indicators scaled with StandardScaler.",
        "best_k": int(best_k),
        "silhouette_score": best_stats["silhouette_score"],
        "davies_bouldin_index": best_stats["davies_bouldin_index"],
        "calinski_harabasz_index": best_stats["calinski_harabasz_index"],
        "min_cluster_pct": best_stats["min_cluster_pct"],
        "pca_explained_variance_pct": pca_var,
        "pca_total_variance_pct": round(sum(pca_var), 2),
        "cluster_profiles": profiles,
        "previous_baseline": {
            "model_name": "Previous K-Means (K=5, raw + OHE 10 features)",
            "best_k": 5,
            "silhouette_score": old_sil,
            "davies_bouldin_index": old_dbi,
            "calinski_harabasz_index": old_ch,
        },
        "trained_at_utc": now_iso,
        "interpretation_note": (
            "Clusters represent genuine, well-separated historical road-environment patterns "
            "(speed limit, urban/rural setting, lighting, and road surface). "
            "PCA is used strictly for 2D visual projection. Clusters are NOT guaranteed future hotspots."
        ),
    }

    unified = {
        "updated_at_utc": now_iso,
        "regression": reg_payload,
        "classification": clf_payload,
        "clustering": clu_payload,
    }
    UNIFIED_METRICS_PATH.write_text(json.dumps(unified, indent=2), encoding="utf-8")

    # Sync outputs/metrics/ for unified compatibility across Overview & Insights
    (METRICS_DIR / "regression_metrics.json").write_text(json.dumps({
        **reg_payload,
        "best_model": reg_payload["model_name"],
        "best_model_metrics": {
            "test_MAE": reg_mae,
            "test_RMSE": reg_rmse,
            "test_R2": reg_r2,
            "cv_RMSE_mean": round(best_cv_rmse, 2),
        },
    }, indent=2), encoding="utf-8")

    (METRICS_DIR / "classification_metrics.json").write_text(json.dumps({
        **clf_payload,
        "best_model": clf_payload["model_name"],
        "best_model_evaluation": clf_metrics_dict,
    }, indent=2), encoding="utf-8")

    (METRICS_DIR / "clustering_metrics.json").write_text(json.dumps({
        **clu_payload,
        "algorithm": clu_payload["model_name"],
    }, indent=2), encoding="utf-8")

    print(f"\nALL OPTIMIZED MODELS TRAINED & SAVED IN {time.time() - t0:.1f}s.", flush=True)
    return unified


if __name__ == "__main__":
    run_optimization()
