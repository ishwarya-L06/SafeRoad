"""Member 2 – Accident Severity Classification (Zero-Leakage Pre-Outcome Pipeline)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    CLEANED_PARQUET_PATH,
    LEAKAGE_COLUMNS,
    METRICS_DIR,
    SEVERITY_MAP,
    SEVERITY_MODEL_PATH,
    ensure_directories,
)

# Strictly pre-outcome contextual features (verified present in STATS19 dataset)
CLASSIFICATION_NUMERIC_FEATURES = [
    "collision_year",
    "month",
    "hour",
    "is_weekend",
    "speed_limit_clean",
]

CLASSIFICATION_CATEGORICAL_FEATURES = [
    "day_name",
    "road_type_label",
    "first_road_class_label",
    "junction_detail_label",
    "junction_control_label",
    "light_label",
    "weather_label",
    "road_surface_label",
    "area_type_label",
]

CLASS_LABELS = ["Fatal", "Serious", "Slight"]


def _build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop",
    )


def _evaluate_classifier(
    y_true: pd.Series,
    y_pred: np.ndarray,
    labels: list[str],
) -> dict[str, Any]:
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class = {
        lbl: {
            "precision": round(float(report[lbl]["precision"]), 4),
            "recall": round(float(report[lbl]["recall"]), 4),
            "f1": round(float(report[lbl]["f1-score"]), 4),
            "support": int(report[lbl]["support"]),
        }
        for lbl in labels
    }
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "labels": labels,
    }


def run_classification_pipeline(
    max_train_samples: int = 120_000,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Train and evaluate leakage-free severity classifiers with class-imbalance handling.
    Uses stratified train/test splitting on the FULL dataset; optional stratified cap
    on training rows keeps training fast and reproducible while keeping the test set
    100% genuine and representative.
    """
    ensure_directories()
    df = pd.read_parquet(CLEANED_PARQUET_PATH)

    num_cols = [c for c in CLASSIFICATION_NUMERIC_FEATURES if c in df.columns]
    cat_cols = [c for c in CLASSIFICATION_CATEGORICAL_FEATURES if c in df.columns]
    feature_cols = num_cols + cat_cols

    # Double-check zero leakage
    leaked = set(feature_cols).intersection(set(LEAKAGE_COLUMNS))
    if leaked:
        raise ValueError(f"Leakage columns detected in classification features: {leaked}")

    # Convert categorical columns cleanly to plain object/str for sklearn
    X = df[feature_cols].copy()
    for c in cat_cols:
        X[c] = X[c].astype(str)
    y = df["severity_label"].astype(str)

    # Full stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # Stratified subsample for training if dataset is very large (test set stays FULL 102,761 rows)
    train_note = f"Full training split ({len(X_train):,} rows)."
    if len(X_train) > max_train_samples:
        X_train, _, y_train, _ = train_test_split(
            X_train, y_train, train_size=max_train_samples,
            stratify=y_train, random_state=random_state,
        )
        train_note = (
            f"Stratified training sample of {len(X_train):,} rows (from full 80% split) "
            f"evaluated on full untouched stratified test set of {len(X_test):,} rows."
        )

    candidates = {
        "Logistic Regression": Pipeline([
            ("preprocessor", _build_preprocessor(num_cols, cat_cols)),
            ("classifier", LogisticRegression(
                class_weight="balanced",
                max_iter=600,
                random_state=random_state,
            )),
        ]),
        "Decision Tree": Pipeline([
            ("preprocessor", _build_preprocessor(num_cols, cat_cols)),
            ("classifier", DecisionTreeClassifier(
                class_weight="balanced",
                max_depth=12,
                min_samples_leaf=40,
                random_state=random_state,
            )),
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", _build_preprocessor(num_cols, cat_cols)),
            ("classifier", RandomForestClassifier(
                n_estimators=140,
                max_depth=14,
                min_samples_leaf=25,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=-1,
            )),
        ]),
    }

    results: dict[str, dict[str, Any]] = {}
    trained_pipelines: dict[str, Any] = {}
    comparison_rows = []

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        ev = _evaluate_classifier(y_test, y_pred, CLASS_LABELS)
        results[name] = ev
        trained_pipelines[name] = pipe
        comparison_rows.append(
            {
                "model": name,
                "accuracy": ev["accuracy"],
                "macro_precision": ev["macro_precision"],
                "macro_recall": ev["macro_recall"],
                "macro_f1": ev["macro_f1"],
                "weighted_f1": ev["weighted_f1"],
                "fatal_recall": ev["per_class"]["Fatal"]["recall"],
                "serious_recall": ev["per_class"]["Serious"]["recall"],
                "slight_recall": ev["per_class"]["Slight"]["recall"],
                "fatal_f1": ev["per_class"]["Fatal"]["f1"],
                "serious_f1": ev["per_class"]["Serious"]["f1"],
                "slight_f1": ev["per_class"]["Slight"]["f1"],
            }
        )

    # Select best model by Macro F1 (appropriate for imbalanced 3-class severity)
    comparison_df = pd.DataFrame(comparison_rows).sort_values("macro_f1", ascending=False)
    best_model_name = str(comparison_df.iloc[0]["model"])
    best_pipe = trained_pipelines[best_model_name]

    # Collect valid UI options from the actual dataset
    feature_options: dict[str, list[Any]] = {}
    for c in cat_cols:
        feature_options[c] = sorted(df[c].dropna().astype(str).unique().tolist())
    speed_options = sorted(df["speed_limit_clean"].dropna().astype(int).unique().tolist())

    # Save top feature importances where available
    top_features: list[dict[str, Any]] = []
    clf = best_pipe.named_steps["classifier"]
    prep = best_pipe.named_steps["preprocessor"]
    try:
        feat_names = prep.get_feature_names_out().tolist()
        if hasattr(clf, "feature_importances_"):
            imps = clf.feature_importances_
        elif hasattr(clf, "coef_"):
            imps = np.mean(np.abs(clf.coef_), axis=0)
        else:
            imps = None
        if imps is not None:
            fi_df = (
                pd.DataFrame({"feature": feat_names, "importance": imps})
                .sort_values("importance", ascending=False)
                .head(15)
            )
            top_features = [
                {"feature": r["feature"], "importance": round(float(r["importance"]), 5)}
                for _, r in fi_df.iterrows()
            ]
    except Exception:
        top_features = []

    bundle = {
        "best_model_name": best_model_name,
        "best_pipeline": best_pipe,
        "all_pipelines": trained_pipelines,
        "numeric_features": num_cols,
        "categorical_features": cat_cols,
        "feature_columns": feature_cols,
        "class_labels": CLASS_LABELS,
        "feature_options": feature_options,
        "speed_limit_options": speed_options,
        "year_range": [int(df["collision_year"].min()), int(df["collision_year"].max())],
        "excluded_leakage_columns": LEAKAGE_COLUMNS,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(bundle, SEVERITY_MODEL_PATH)

    metrics_payload = {
        "target": "collision_severity (mapped to Fatal / Serious / Slight)",
        "total_records": int(len(df)),
        "train_records_used": int(len(X_train)),
        "test_records": int(len(X_test)),
        "training_note": train_note,
        "class_distribution": {
            str(k): int(v) for k, v in y.value_counts().reindex(CLASS_LABELS).fillna(0).items()
        },
        "class_distribution_pct": {
            str(k): round(float(v / len(y) * 100), 2)
            for k, v in y.value_counts().reindex(CLASS_LABELS).fillna(0).items()
        },
        "features_used": feature_cols,
        "excluded_leakage_columns": LEAKAGE_COLUMNS,
        "imbalance_strategy": "Stratified splitting + balanced class weights (training only).",
        "selection_metric": "Macro F1-score (prioritising minority Fatal & Serious recall alongside overall balance).",
        "best_model": best_model_name,
        "best_model_evaluation": results[best_model_name],
        "all_models_evaluation": results,
        "model_comparison": comparison_rows,
        "top_features": top_features,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "limitations": (
            "Severe class imbalance (Fatal ~1.5%) limits precision on the Fatal class when using "
            "only pre-outcome road, weather, lighting, and time conditions. Predictions are "
            "experimental statistical probabilities, not guarantees of individual crash outcomes."
        ),
    }
    with open(METRICS_DIR / "classification_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return metrics_payload


if __name__ == "__main__":
    res = run_classification_pipeline()
    print(f"Classification completed. Best model: {res['best_model']}")
    for row in res["model_comparison"]:
        print(" ", row)
