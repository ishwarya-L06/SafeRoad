"""Accident Trend Prediction page – displays ONLY the final optimized regression model."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    BEST_REGRESSION_MODEL_PATH,
    COLORS,
    PREDICTIONS_DIR,
    REGRESSION_PREPROCESSOR_PATH,
)
from src.utils import load_joblib_model, render_disclaimer, render_kpi_card, render_page_header
from src.visualizations import PLOTLY_BASE_LAYOUT


def render(
    df_full: pd.DataFrame,
    df_filtered: pd.DataFrame,
    active_tags: list[str],
    metrics: dict[str, Any],
) -> None:
    render_page_header(
        "📈 Accident Trend Forecasting",
        "Statistical monthly collision count estimates from the final selected and optimized regression model.",
        accent=COLORS["royal_blue"],
    )

    reg = metrics.get("regression")
    bundle = load_joblib_model(str(BEST_REGRESSION_MODEL_PATH))
    prep = load_joblib_model(str(REGRESSION_PREPROCESSOR_PATH))

    if not reg or not bundle or prep is None:
        st.error("Optimized regression model not found. Run `python -m src.optimize_pipeline` first.")
        return

    model_name = bundle["model_name"]
    m = reg.get("metrics") or reg.get("best_model_metrics", {})
    mae = m.get("MAE", m.get("test_MAE", 0))
    rmse = m.get("RMSE", m.get("test_RMSE", 0))
    r2 = m.get("R2", m.get("test_R2", 0))

    st.info(
        "Global sidebar filters are intentionally **not** applied to historical forecast evaluation, "
        "which uses the complete chronological 60-month series to prevent data leakage."
    )

    # Best-model KPI cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Selected Best Model", "Ridge Regression", model_name, COLORS["royal_blue"], "🏆")
    with k2:
        render_kpi_card("R² Score (Test)", f"{r2:.4f}", f"Holdout: {reg.get('test_period', '')}", COLORS["teal"], "📊")
    with k3:
        render_kpi_card("MAE (Test)", f"{mae:,.1f}", "Mean absolute error (collisions/mo)", COLORS["dark_blue"], "📏")
    with k4:
        render_kpi_card("RMSE (Test)", f"{rmse:,.1f}", f"CV RMSE: {reg.get('cv_RMSE_mean', 0):,.1f}", COLORS["orange"], "📐")

    # Actual vs Predicted + Future statistical estimate chart
    hist_path = PREDICTIONS_DIR / "monthly_history.csv"
    test_path = PREDICTIONS_DIR / "regression_test_predictions.csv"
    hist_df = pd.read_csv(hist_path) if hist_path.exists() else pd.DataFrame()
    test_df = pd.read_csv(test_path) if test_path.exists() else pd.DataFrame()
    fc_df = pd.DataFrame(bundle.get("future_forecast", []))

    fig = go.Figure()
    if not hist_df.empty:
        fig.add_trace(
            go.Scatter(
                x=hist_df["date"], y=hist_df["count"],
                mode="lines+markers",
                name="Historical Actuals",
                line=dict(color=COLORS["dark_blue"], width=2.4),
                marker=dict(size=4),
                hovertemplate="<b>%{x}</b><br>Actual: %{y:,}<extra></extra>",
            )
        )
    if not test_df.empty and "predicted_count" in test_df.columns:
        fig.add_trace(
            go.Scatter(
                x=test_df["date"], y=test_df["predicted_count"],
                mode="lines+markers",
                name="Holdout Test Predictions",
                line=dict(color=COLORS["orange"], width=2.5, dash="dash"),
                marker=dict(size=6, symbol="diamond"),
                hovertemplate="<b>%{x}</b><br>Predicted: %{y:,.1f}<extra></extra>",
            )
        )
    if not fc_df.empty:
        fig.add_trace(
            go.Scatter(
                x=fc_df["date"], y=fc_df["predicted_count"],
                mode="lines+markers",
                name="Future Statistical Estimates (12 mo)",
                line=dict(color=COLORS["teal"], width=2.6, dash="dot"),
                marker=dict(size=6),
                hovertemplate="<b>%{x}</b><br>Estimate: %{y:,.1f}<extra></extra>",
            )
        )

    fig.update_layout(
        title=f"Monthly Collisions: Historical Actuals, Test Predictions & Forecast – {model_name}",
        height=420,
        xaxis_title="Month",
        yaxis_title="Monthly Collision Count",
        **PLOTLY_BASE_LAYOUT,
    )
    st.plotly_chart(fig, width="stretch")

    # Actual vs Predicted bar zoom + Interactive Month Estimator
    c1, c2 = st.columns([1.25, 1])
    with c1:
        if not test_df.empty and "predicted_count" in test_df.columns:
            fig_z = go.Figure()
            fig_z.add_trace(go.Bar(x=test_df["year_month"], y=test_df["actual_count"], name="Actual", marker_color=COLORS["royal_blue"]))
            fig_z.add_trace(go.Bar(x=test_df["year_month"], y=test_df["predicted_count"], name="Predicted", marker_color=COLORS["orange"]))
            fig_z.update_layout(
                title=f"Actual vs Predicted on Untouched Test Period ({reg.get('test_period', '')})",
                barmode="group",
                height=340,
                **PLOTLY_BASE_LAYOUT,
            )
            st.plotly_chart(fig_z, width="stretch")

    with c2:
        st.markdown('<div class="sr-card"><h4 style="margin:0 0 6px 0;">Estimate Future Month Count</h4>'
                    '<p style="margin:0; font-size:0.82rem; color:#64748B;">Uses saved <code>best_regression_model.joblib</code> and calendar features.</p></div>',
                    unsafe_allow_html=True)
        fc1, fc2 = st.columns(2)
        with fc1:
            est_year = st.selectbox("Target Year", [2026, 2027, 2028], index=0)
        with fc2:
            est_month = st.selectbox(
                "Target Month",
                list(range(1, 13)),
                format_func=lambda x: pd.Timestamp(2026, x, 1).strftime("%B"),
            )
        last_dt = pd.Timestamp(bundle["last_date"])
        target_dt = pd.Timestamp(est_year, est_month, 1)
        months_ahead = (target_dt.year - last_dt.year) * 12 + (target_dt.month - last_dt.month)
        dr = pd.date_range(target_dt, target_dt + pd.offsets.MonthEnd(0), freq="D")
        feat_row = {
            "time_idx": float(bundle["last_time_idx"]) + months_ahead,
            "days_in_month": float(target_dt.days_in_month),
            "n_fridays": float((dr.day_of_week == 4).sum()),
            "is_lockdown": 0.0,
        }
        for k in range(1, 13):
            feat_row[f"m_{k}"] = 1.0 if est_month == k else 0.0
        X_one = pd.DataFrame([feat_row])[bundle["feature_columns"]]
        pred_val = max(0.0, float(bundle["model"].predict(prep.transform(X_one))[0]))

        st.markdown(
            f"""
            <div style="background:#EFF6FF; border:1px solid #BFDBFE; border-left:4px solid {COLORS['royal_blue']};
                        border-radius:10px; padding:14px 16px; margin-top:8px;">
                <div style="font-size:0.78rem; font-weight:600; color:{COLORS['muted']}; text-transform:uppercase;">
                    Statistical Estimate for {target_dt.strftime('%B %Y')}
                </div>
                <div style="font-size:1.9rem; font-weight:800; color:{COLORS['royal_blue']}; margin:2px 0;">
                    {pred_val:,.0f} collisions
                </div>
                <div style="font-size:0.78rem; color:{COLORS['slate']};">
                    Calendar days: {target_dt.days_in_month} · Fridays: {int(feat_row['n_fridays'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not fc_df.empty:
            with st.expander("View Next 12 Months Estimate Table"):
                st.dataframe(
                    fc_df[["year_month", "predicted_count"]].rename(
                        columns={"year_month": "Month", "predicted_count": "Estimated Count"}
                    ),
                    hide_index=True, width="stretch",
                )

    with st.expander("ℹ️ Methodology & Limitations"):
        st.markdown(reg.get("note", ""))

    render_disclaimer()
