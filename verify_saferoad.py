"""Comprehensive end-to-end verification suite for SafeRoad."""

import py_compile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd

from src.config import (
    CLEANED_PARQUET_PATH,
    CLUSTERING_MODEL_PATH,
    PREPROCESSING_OBJECTS_PATH,
    RAW_DATA_PATH,
    REGRESSION_MODEL_PATH,
    SEVERITY_MODEL_PATH,
)
from src.insights import (
    generate_geographic_insights,
    generate_lighting_insights,
    generate_model_insights,
    generate_overview_findings,
    generate_road_insights,
    generate_severity_insights,
    generate_temporal_insights,
    generate_weather_insights,
)
from src.utils import get_filtered_data, load_all_metrics

print("1. Raw CSV preservation check...")
assert RAW_DATA_PATH.exists(), "Raw CSV missing!"
assert RAW_DATA_PATH.stat().st_size == 97669586, f"Unexpected CSV size: {RAW_DATA_PATH.stat().st_size}"
print("   OK - Exact byte size preserved (97,669,586 bytes).")

print("2. Cleaned parquet & models load check...")
df = pd.read_parquet(CLEANED_PARQUET_PATH)
assert len(df) == 513801
reg_b = joblib.load(REGRESSION_MODEL_PATH)
clf_b = joblib.load(SEVERITY_MODEL_PATH)
clu_b = joblib.load(CLUSTERING_MODEL_PATH)
prep_b = joblib.load(PREPROCESSING_OBJECTS_PATH)
print(f"   OK - Loaded {len(df):,} rows and all 4 .pkl bundles.")

print("3. Regression inference check...")
fc_key = reg_b["best_model_name"]
fc_rows = reg_b["future_forecasts"][fc_key]
assert len(fc_rows) == 12 and all(r["predicted_count"] > 0 for r in fc_rows)
print(f"   OK - {fc_key} produced 12 valid forecasts (first: {fc_rows[0]}).")

print("4. Severity classification inference check...")
sample_in = pd.DataFrame([{
    "collision_year": 2025,
    "month": 11,
    "hour": 17,
    "is_weekend": 0,
    "speed_limit_clean": 60,
    "day_name": "Friday",
    "road_type_label": "Single carriageway",
    "first_road_class_label": "A",
    "junction_detail_label": "Not at junction",
    "junction_control_label": "Not at junction / missing",
    "light_label": "Darkness – no lighting",
    "weather_label": "Raining no high winds",
    "road_surface_label": "Wet or damp",
    "area_type_label": "Rural",
}])[clf_b["feature_columns"]]
pred = clf_b["best_pipeline"].predict(sample_in)[0]
proba = clf_b["best_pipeline"].predict_proba(sample_in)[0]
assert pred in {"Fatal", "Serious", "Slight"}
assert abs(float(proba.sum()) - 1.0) < 1e-4
print(f"   OK - Predicted '{pred}' with probs {dict(zip(clf_b['best_pipeline'].classes_, [round(float(p),3) for p in proba]))}")

print("5. Clustering check...")
clu_names = clu_b["cluster_names"]
assert len(set(clu_names.values())) == len(clu_names), f"Duplicate cluster names: {clu_names}"
print("   OK - Distinct cluster names:")
for k, v in clu_names.items():
    print(f"      {v}")

print("6. Global filtering & dynamic insights check (full / subset / empty)...")
sub = get_filtered_data(df, {"years": [2024], "severities": ["Fatal", "Serious"]})
assert len(sub) > 0 and set(sub["collision_year"].unique()) == {2024}
assert set(sub["severity_label"].astype(str).unique()).issubset({"Fatal", "Serious"})
empty_df = get_filtered_data(df, {"years": []})
assert empty_df.empty

metrics = load_all_metrics()
for label, target in [("full", df), ("subset", sub), ("empty", empty_df)]:
    all_ins = (
        generate_temporal_insights(target)
        + generate_severity_insights(target)
        + generate_road_insights(target)
        + generate_weather_insights(target)
        + generate_lighting_insights(target)
        + generate_geographic_insights(target)
        + generate_overview_findings(target, metrics)
    )
    if label == "empty":
        assert all_ins == [], "Expected no insights on empty dataset"
    else:
        assert len(all_ins) >= 6
assert len(generate_model_insights(metrics)) == 3
print(f"   OK - Filtered subset rows={len(sub):,}; empty handling clean.")

print("7. Syntax & import check across app.py, pages/, src/...")
py_files = [ROOT / "app.py"] + list((ROOT / "src").glob("*.py")) + list((ROOT / "pages").glob("*.py"))
for pf in py_files:
    py_compile.compile(str(pf), doraise=True)
import pages.overview, pages.accident_analytics, pages.trend_prediction
import pages.severity_classification, pages.accident_clustering
import pages.model_performance, pages.dataset_explorer, pages.project_overview
print(f"   OK - Compiled {len(py_files)} Python files and imported all 8 pages cleanly.")

print("\nALL END-TO-END VERIFICATION CHECKS PASSED!")
