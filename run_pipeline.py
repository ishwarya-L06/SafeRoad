"""Execute the full SafeRoad backend ML & analytics pipeline."""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import run_preprocessing_pipeline
from src.eda import run_eda_pipeline
from src.prediction import run_regression_pipeline
from src.classification import run_classification_pipeline
from src.clustering import run_clustering_pipeline


def main():
    t0 = time.time()
    print("=== [1/5] PREPROCESSING ===")
    s = time.time()
    prep = run_preprocessing_pipeline()
    cs = prep["cleaning_summary"]
    print(f"Done in {time.time()-s:.1f}s | Rows: {cs['rows_cleaned']:,} | Cols: {cs['columns_raw']}->{cs['columns_cleaned']} | Years: {cs['year_min']}-{cs['year_max']}")

    print("\n=== [2/5] EDA ===")
    s = time.time()
    eda = run_eda_pipeline()
    print(f"Done in {time.time()-s:.1f}s | Charts: {len(eda['saved_charts'])}")

    print("\n=== [3/5] REGRESSION (MEMBER 1) ===")
    s = time.time()
    reg = run_regression_pipeline()
    print(f"Done in {time.time()-s:.1f}s | Best: {reg['best_model']}")
    for r in reg["model_comparison"]:
        print(f"  {r['model']}: MAE={r['test_MAE']}, RMSE={r['test_RMSE']}, R2={r['test_R2']} (CV RMSE={r['cv_RMSE_mean']})")

    print("\n=== [4/5] CLASSIFICATION (MEMBER 2) ===")
    s = time.time()
    clf = run_classification_pipeline()
    print(f"Done in {time.time()-s:.1f}s | Best: {clf['best_model']}")
    for r in clf["model_comparison"]:
        print(f"  {r['model']}: Acc={r['accuracy']}, MacroF1={r['macro_f1']}, FatalRec={r['fatal_recall']}, SeriousRec={r['serious_recall']}, SlightRec={r['slight_recall']}")

    print("\n=== [5/5] CLUSTERING (MEMBER 3) ===")
    s = time.time()
    clu = run_clustering_pipeline()
    print(f"Done in {time.time()-s:.1f}s | Best K={clu['best_k']}, Sil={clu['silhouette_score']}, DBI={clu['davies_bouldin_index']}")
    print(f"  DBSCAN: clusters={clu['dbscan_comparison']['n_clusters']}, noise={clu['dbscan_comparison']['noise_pct']}%")
    for p in clu["cluster_profiles"]:
        print(f"  {p['cluster_name']} (n={p['size']:,}, {p['share_pct']}%, Fatal={p['fatal_pct']}%)")

    print(f"\nALL 5 STAGES COMPLETED SUCCESSFULLY IN {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
