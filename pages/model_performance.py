"""Model Performance page – displays ONLY the final optimized models & actual results."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import COLORS, PREDICTIONS_DIR
from src.utils import render_disclaimer, render_kpi_card, render_page_header
from src.visualizations import PLOTLY_BASE_LAYOUT, chart_confusion_matrix


def render(
    df_full: pd.DataFrame,
    df_filtered: pd.DataFrame,
    active_tags: list[str],
    metrics: dict[str, Any],
) -> None:
    render_page_header(
        "⚖️ Final Model Performance",
        "Verified untouched-test evaluation for the selected best regression, classification, and clustering models.",
        accent=COLORS["dark_blue"],
    )

    tab_reg, tab_clf, tab_clu = st.tabs(
        ["📈 Regression", "🎯 Classification", "🧩 Clustering (Before vs After)"]
    )

    # REGRESSION
    with tab_reg:
        reg = metrics.get("regression")
        if not reg:
            st.warning("Regression model not trained.")
        else:
            m = reg.get("metrics") or reg.get("best_model_metrics", {})
            prev = reg.get("previous_baseline", {})
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card("Selected Best Model", "Ridge Regression", reg.get("model_name", ""), COLORS["royal_blue"], "🏆")
            with k2:
                render_kpi_card("R² Score", f"{m.get('R2', m.get('test_R2', 0)):.4f}", f"Was {prev.get('R2', 0):.4f}", COLORS["teal"])
            with k3:
                render_kpi_card("MAE", f"{m.get('MAE', m.get('test_MAE', 0)):,.2f}", f"Was {prev.get('MAE', 0):,.2f}", COLORS["dark_blue"])
            with k4:
                render_kpi_card("RMSE", f"{m.get('RMSE', m.get('test_RMSE', 0)):,.2f}", f"Was {prev.get('RMSE', 0):,.2f}", COLORS["orange"])

            test_path = PREDICTIONS_DIR / "regression_test_predictions.csv"
            if test_path.exists():
                tdf = pd.read_csv(test_path)
                pcol = "predicted_count" if "predicted_count" in tdf.columns else next((c for c in tdf.columns if c.endswith("_pred")), None)
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=tdf["year_month"], y=tdf["actual_count"], mode="lines+markers", name="Actual", line=dict(color=COLORS["dark_blue"], width=2.5)))
                if pcol:
                    fig.add_trace(go.Scatter(x=tdf["year_month"], y=tdf[pcol], mode="lines+markers", name="Predicted", line=dict(color=COLORS["orange"], width=2.5, dash="dash")))
                fig.update_layout(title=f"Actual vs Predicted ({reg.get('test_period', '')})", height=350, **PLOTLY_BASE_LAYOUT)
                st.plotly_chart(fig, width="stretch")

            st.info(reg.get("note", ""))

    # CLASSIFICATION
    with tab_clf:
        clf = metrics.get("classification")
        if not clf:
            st.warning("Classification model not trained.")
        else:
            ev = clf.get("evaluation") or clf.get("best_model_evaluation", {})
            prev = clf.get("previous_baseline", {})
            k1, k2, k3, k4, k5 = st.columns(5)
            with k1:
                render_kpi_card("Selected Best Model", "HistGradientBoost", clf.get("model_name", ""), COLORS["orange"], "🏆")
            with k2:
                render_kpi_card("Accuracy", f"{ev.get('accuracy', 0):.2%}", f"Was {prev.get('accuracy', 0):.2%}", COLORS["royal_blue"])
            with k3:
                render_kpi_card("Weighted F1", f"{ev.get('weighted_f1', 0):.4f}", f"Was {prev.get('weighted_f1', 0):.4f}", COLORS["teal"])
            with k4:
                render_kpi_card("Macro F1", f"{ev.get('macro_f1', 0):.4f}", f"Was {prev.get('macro_f1', 0):.4f}", COLORS["dark_blue"])
            with k5:
                render_kpi_card("ROC-AUC (Macro)", f"{ev.get('roc_auc_macro_ovr', 0):.4f}", f"Weighted: {ev.get('roc_auc_weighted_ovr', 0):.4f}", COLORS["cyan"])

            c1, c2 = st.columns([1.05, 1])
            with c1:
                st.plotly_chart(
                    chart_confusion_matrix(ev["confusion_matrix"], ev["labels"], title="Confusion Matrix – Final Model"),
                    width="stretch",
                )
            with c2:
                st.markdown("##### Per-Class Evaluation (Untouched Test Set)")
                pc_rows = [
                    {
                        "Severity Class": lbl,
                        "Precision": round(vals["precision"], 4),
                        "Recall": round(vals["recall"], 4),
                        "F1-Score": round(vals["f1"], 4),
                        "Support": f"{vals['support']:,}",
                    }
                    for lbl, vals in ev.get("per_class", {}).items()
                ]
                st.dataframe(pd.DataFrame(pc_rows), hide_index=True, width="stretch")
                st.caption(f"**Imbalance Handling:** {clf.get('imbalance_strategy', '')}")
            st.warning(clf.get("limitations", ""))

    # CLUSTERING (Before vs After)
    with tab_clu:
        clu = metrics.get("clustering")
        if not clu:
            st.warning("Clustering model not trained.")
        else:
            prev = clu.get("previous_baseline", {})
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card("Selected Best Model", f"K-Means (K={clu['best_k']})", "Clean 4D space", COLORS["teal"], "🏆")
            with k2:
                render_kpi_card("Silhouette", f"{clu['silhouette_score']:.4f}", f"Was {prev.get('silhouette_score', 0):.4f}", COLORS["royal_blue"])
            with k3:
                render_kpi_card("Davies–Bouldin", f"{clu['davies_bouldin_index']:.4f}", f"Was {prev.get('davies_bouldin_index', 0):.4f}", COLORS["orange"])
            with k4:
                render_kpi_card("Calinski–Harabasz", f"{clu.get('calinski_harabasz_index', 0):,.1f}", f"Was {prev.get('calinski_harabasz_index', 0):,.1f}", COLORS["dark_blue"])

            st.markdown("##### Before vs After Clustering Improvement")
            ba_df = pd.DataFrame([
                {"Metric": "Number of Clusters (K)", "Previous Baseline": prev.get("best_k", 5), "Optimized Model": clu["best_k"]},
                {"Metric": "Silhouette Score (↑ higher better)", "Previous Baseline": prev.get("silhouette_score", 0), "Optimized Model": clu["silhouette_score"]},
                {"Metric": "Davies–Bouldin Index (↓ lower better)", "Previous Baseline": prev.get("davies_bouldin_index", 0), "Optimized Model": clu["davies_bouldin_index"]},
                {"Metric": "Calinski–Harabasz Index (↑ higher better)", "Previous Baseline": prev.get("calinski_harabasz_index", 0), "Optimized Model": clu.get("calinski_harabasz_index", 0)},
            ])
            st.dataframe(ba_df, hide_index=True, width="stretch")
            st.info(clu.get("interpretation_note", ""))

    render_disclaimer()
