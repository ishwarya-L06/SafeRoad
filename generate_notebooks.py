"""Generate valid Jupyter notebooks (nbformat v4) backed by SafeRoad src/ modules."""

import json
from pathlib import Path

NB_DIR = Path(__file__).resolve().parent / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)


def make_nb(cells: list[tuple[str, str]]) -> dict:
    out = []
    for kind, src in cells:
        lines = [line + "\n" for line in src.splitlines()]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        cell = {
            "cell_type": kind,
            "metadata": {},
            "source": lines,
        }
        if kind == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        out.append(cell)
    return {
        "cells": out,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


notebooks = {
    "01_data_preprocessing.ipynb": [
        ("markdown", "# 01 – Data Preprocessing\nSafeRoad – UK DfT STATS19 Historical Collisions (`data/collisions.csv`).\n\nPreserves the original CSV unmodified and outputs cleaned Parquet plus quality/missing/duplicate reports."),
        ("code", "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent))\n\nimport pandas as pd\nfrom src.config import RAW_DATA_PATH\nfrom src.preprocessing import discover_schema, build_missing_value_report, build_duplicate_report, run_preprocessing_pipeline"),
        ("code", "raw_df = pd.read_csv(RAW_DATA_PATH, low_memory=False)\nschema = discover_schema(raw_df)\nprint('Shape:', raw_df.shape)\nprint('Detected columns:', schema['detected_columns'])\nprint('Duplicates:', build_duplicate_report(raw_df))"),
        ("code", "missing = build_missing_value_report(raw_df)\nmissing.head(15)"),
        ("code", "report = run_preprocessing_pipeline()\nreport['cleaning_summary']"),
    ],
    "02_exploratory_analysis.ipynb": [
        ("markdown", "# 02 – Exploratory Data Analysis\nAnalyses temporal, severity, road layout, speed, weather, lighting, surface, and regional distributions.\n\n*Note: Raw counts are NOT exposure-adjusted accident risk.*"),
        ("code", "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent))\n\nimport pandas as pd\nfrom src.config import CLEANED_PARQUET_PATH\nfrom src.eda import compute_eda_summary, run_eda_pipeline"),
        ("code", "df = pd.read_parquet(CLEANED_PARQUET_PATH)\nsummary = compute_eda_summary(df)\nprint('Total records:', f\"{summary['total_records']:,}\")\nprint('By year:', summary['by_year'])\nprint('By severity:', summary['by_severity'])"),
        ("code", "eda_result = run_eda_pipeline()\nprint('Saved static charts:', eda_result['saved_charts'])"),
    ],
    "03_accident_prediction.ipynb": [
        ("markdown", "# 03 – Accident Trend Prediction (Member 1 – Regression)\nMonthly collision count forecasting using Linear Regression and Random Forest Regressor with chronological `TimeSeriesSplit` validation and holdout test evaluation."),
        ("code", "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent))\n\nimport pandas as pd\nfrom src.prediction import run_regression_pipeline"),
        ("code", "reg_metrics = run_regression_pipeline()\nprint('Best model:', reg_metrics['best_model'])\npd.DataFrame(reg_metrics['model_comparison'])"),
    ],
    "04_severity_classification.ipynb": [
        ("markdown", "# 04 – Accident Severity Classification (Member 2)\nStrictly pre-outcome, zero-leakage classification (`Fatal`, `Serious`, `Slight`) using Logistic Regression, Decision Tree, and Random Forest Classifier with balanced class weights and mandatory per-class recall and F1-score."),
        ("code", "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent))\n\nimport pandas as pd\nfrom src.classification import run_classification_pipeline"),
        ("code", "clf_metrics = run_classification_pipeline()\nprint('Best model:', clf_metrics['best_model'])\npd.DataFrame(clf_metrics['model_comparison'])"),
        ("code", "clf_metrics['best_model_evaluation']['per_class']"),
    ],
    "05_accident_clustering.ipynb": [
        ("markdown", "# 05 – Accident Pattern Clustering (Member 3)\nUnsupervised K-Means clustering with dynamic profile-based naming and DBSCAN density comparison.\n\n*Clusters describe historical similarity, NOT guaranteed future hotspots.*"),
        ("code", "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent))\n\nimport pandas as pd\nfrom src.clustering import run_clustering_pipeline"),
        ("code", "clu_metrics = run_clustering_pipeline()\nprint('Best K:', clu_metrics['best_k'], '| Silhouette:', clu_metrics['silhouette_score'], '| DBI:', clu_metrics['davies_bouldin_index'])\npd.DataFrame(clu_metrics['cluster_profiles'])"),
        ("code", "print('DBSCAN comparison:', clu_metrics['dbscan_comparison'])"),
    ],
}

for fname, cells in notebooks.items():
    nb = make_nb(cells)
    (NB_DIR / fname).write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print("Wrote", fname)
