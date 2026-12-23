"""Final verification for the optimized SafeRoad ML system & dashboard."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd

REQUIRED_FILES = [
    "best_regression_model.joblib",
    "best_classification_model.joblib",
    "best_clustering_model.joblib",
    "regression_preprocessor.joblib",
    "classification_preprocessor.joblib",
    "clustering_preprocessor.joblib",
    "model_metrics.json",
]

print("1. Verify raw dataset preserved...")
raw = ROOT / "data" / "collisions.csv"
assert raw.exists() and raw.stat().st_size == 97669586
print("   OK - data/collisions.csv untouched (97,669,586 bytes).")

print("2. Verify all 7 required model artifacts exist and load...")
models_dir = ROOT / "models"
for fn in REQUIRED_FILES:
    p = models_dir / fn
    assert p.exists(), f"Missing {p}"
    print(f"   OK - {fn} ({p.stat().st_size:,} bytes)")

reg_b = joblib.load(models_dir / "best_regression_model.joblib")
reg_p = joblib.load(models_dir / "regression_preprocessor.joblib")
clf_b = joblib.load(models_dir / "best_classification_model.joblib")
clf_p = joblib.load(models_dir / "classification_preprocessor.joblib")
clu_b = joblib.load(models_dir / "best_clustering_model.joblib")
clu_p = joblib.load(models_dir / "clustering_preprocessor.joblib")
mm = json.loads((models_dir / "model_metrics.json").read_text())

print("3. Verify live inference with saved joblib artifacts...")
from src.optimize_pipeline import engineer_classification_features, engineer_clustering_features

# Regression inference
row_r = {"time_idx": float(reg_b["last_time_idx"]) + 1, "days_in_month": 31.0, "n_fridays": 5.0, "is_lockdown": 0.0}
for k in range(1, 13):
    row_r[f"m_{k}"] = 1.0 if k == 1 else 0.0
pred_r = float(reg_b["model"].predict(reg_p.transform(pd.DataFrame([row_r])[reg_b["feature_columns"]]))[0])
assert pred_r > 0
print(f"   OK - Regression inference (Jan 2026): {pred_r:,.1f} collisions")

# Classification inference
row_c = pd.DataFrame([{
    "collision_year": 2025, "month": 11, "hour": 17, "is_weekend": 0,
    "speed_limit_clean": 60, "day_name": "Friday",
    "road_type_label": "Single carriageway", "first_road_class_label": "A",
    "junction_detail_label": "Not at junction",
    "junction_control_label": "Not at junction / missing",
    "light_label": "Darkness – no lighting", "weather_label": "Raining no high winds",
    "road_surface_label": "Wet or damp", "area_type_label": "Rural",
    "region_label": "Devon and Cornwall", "pedestrian_crossing": 0,
    "carriageway_hazards": 0, "trunk_road_flag": 2,
}])
Xt_c = clf_p.transform(engineer_classification_features(row_c)[clf_b["feature_columns"]])
pred_c = str(clf_b["model"].predict(Xt_c)[0])
proba_c = clf_b["model"].predict_proba(Xt_c)[0]
assert pred_c in {"Fatal", "Serious", "Slight"} and abs(proba_c.sum() - 1.0) < 1e-4
print(f"   OK - Classification inference: {pred_c} {dict(zip(clf_b['class_labels'], [round(float(x),3) for x in proba_c]))}")

# Clustering inference
row_cl = pd.DataFrame([{"speed_limit_clean": 60, "urban_or_rural_area": 2, "light_conditions": 6, "road_surface_conditions": 2}])
Xt_cl = clu_p.transform(engineer_clustering_features(row_cl))
cid = int(clu_b["model"].predict(Xt_cl)[0])
print(f"   OK - Clustering inference: {clu_b['cluster_names'][cid]}")

print("4. Verify all 8 Streamlit pages via AppTest...")
from streamlit.testing.v1 import AppTest
at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
assert not at.exception, f"Overview error: {at.exception}"
print("   Overview: OK")

for page in [
    "Accident Analytics", "Trend Prediction", "Severity Classification",
    "Accident Clustering", "Model Performance", "Dataset Explorer", "Project Overview",
]:
    at.session_state["active_page"] = page
    at.run(timeout=45)
    assert not at.exception, f"{page} error: {at.exception}"
    if page == "Severity Classification":
        # Click submit button inside form
        btns = [b for b in at.button if "ANALYSE SEVERITY" in b.label]
        if btns:
            btns[0].click().run(timeout=45)
            assert not at.exception, f"Severity submit error: {at.exception}"
    print(f"   {page}: OK")

print("\n5. METRICS SUMMARY FROM models/model_metrics.json:")
print("   REG:", mm["regression"]["model_name"], mm["regression"]["metrics"])
print("   CLF:", mm["classification"]["model_name"], {
    k: mm["classification"]["evaluation"][k]
    for k in ["accuracy", "weighted_f1", "macro_f1", "weighted_precision", "weighted_recall", "roc_auc_macro_ovr", "roc_auc_weighted_ovr"]
})
print("   CLU:", mm["clustering"]["model_name"], {
    k: mm["clustering"][k]
    for k in ["best_k", "silhouette_score", "davies_bouldin_index", "calinski_harabasz_index", "pca_total_variance_pct"]
})
print("\nALL OPTIMIZED CHECKS PASSED!")
