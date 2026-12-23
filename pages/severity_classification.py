"""Accident Severity Classification page – ONLY final optimized model."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    BEST_CLASSIFICATION_MODEL_PATH,
    CLASSIFICATION_PREPROCESSOR_PATH,
    COLORS,
    SEVERITY_COLORS,
)
from src.optimize_pipeline import engineer_classification_features
from src.utils import load_joblib_model, render_disclaimer, render_kpi_card, render_page_header
from src.visualizations import PLOTLY_BASE_LAYOUT, chart_confusion_matrix


def render(
    df_full: pd.DataFrame,
    df_filtered: pd.DataFrame,
    active_tags: list[str],
    metrics: dict[str, Any],
) -> None:
    render_page_header(
        "🎯 Accident Severity Classification",
        "Predict severity probabilities from strictly pre-outcome circumstances using the final optimized model.",
        accent=COLORS["orange"],
    )

    bundle = load_joblib_model(str(BEST_CLASSIFICATION_MODEL_PATH))
    prep = load_joblib_model(str(CLASSIFICATION_PREPROCESSOR_PATH))
    clf = metrics.get("classification")

    if not bundle or prep is None or not clf:
        st.error("Optimized classification model not found. Run `python -m src.optimize_pipeline` first.")
        return

    model_name = bundle["model_name"]
    ev = clf.get("evaluation") or clf.get("best_model_evaluation", {})
    pc = ev.get("per_class", {})
    opts = bundle["feature_options"]
    yr_min, yr_max = bundle["year_range"]
    speed_opts = bundle["speed_limit_options"]
    class_labels = list(bundle["class_labels"])

    # Best-model metric strip
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Best Model", "HistGradientBoost", model_name, COLORS["orange"], "🏆")
    with k2:
        render_kpi_card("Accuracy", f"{ev.get('accuracy', 0):.2%}", f"{clf.get('test_records', 0):,} test rows", COLORS["royal_blue"], "✅")
    with k3:
        render_kpi_card("Weighted F1", f"{ev.get('weighted_f1', 0):.3f}", f"Macro F1: {ev.get('macro_f1', 0):.3f}", COLORS["teal"], "🎯")
    with k4:
        render_kpi_card("Weighted Prec / Rec", f"{ev.get('weighted_precision', ev.get('macro_precision', 0)):.3f}", f"Recall: {ev.get('weighted_recall', ev.get('macro_recall', 0)):.3f}", COLORS["dark_blue"], "📊")
    with k5:
        render_kpi_card("ROC-AUC (OVR)", f"{ev.get('roc_auc_macro_ovr', 0):.3f}", f"Weighted: {ev.get('roc_auc_weighted_ovr', 0):.3f}", COLORS["cyan"], "📈")

    left, right = st.columns([1.05, 1.0], gap="large")

    with left:
        st.markdown(
            '<div class="sr-card"><h4 style="margin:0 0 4px 0;">Enter Accident Circumstances</h4>'
            '<p style="margin:0; font-size:0.82rem; color:#64748B;">Strictly pre-outcome inputs — zero target leakage variables.</p></div>',
            unsafe_allow_html=True,
        )
        with st.form("severity_input_form"):
            c1, c2 = st.columns(2)
            with c1:
                sel_year = st.selectbox("Collision Year", list(range(yr_max, yr_min - 1, -1)))
                sel_month = st.slider("Month (1–12)", 1, 12, 6)
                sel_hour = st.slider("Hour of Day (0–23)", 0, 23, 17)
                sel_day = st.selectbox("Day of Week", opts.get("day_name", ["Friday"]))
                sel_speed = st.selectbox("Speed Limit (mph)", speed_opts, index=speed_opts.index(30) if 30 in speed_opts else 0)
                sel_area = st.selectbox("Urban or Rural Area", opts.get("area_type_label", ["Urban"]))
                sel_region = st.selectbox("Police Force / Region", opts.get("region_label", ["Metropolitan Police"]))
            with c2:
                sel_road = st.selectbox("Road Type", opts.get("road_type_label", ["Single carriageway"]))
                sel_class = st.selectbox("First Road Class", opts.get("first_road_class_label", ["A"]))
                sel_jdet = st.selectbox("Junction Detail", opts.get("junction_detail_label", ["Not at junction"]))
                sel_jctrl = st.selectbox("Junction Control", opts.get("junction_control_label", ["Not at junction / missing"]))
                sel_light = st.selectbox("Lighting Conditions", opts.get("light_label", ["Daylight"]))
                sel_weather = st.selectbox("Weather Conditions", opts.get("weather_label", ["Fine no high winds"]))
                sel_surface = st.selectbox("Road Surface", opts.get("road_surface_label", ["Dry"]))
            submitted = st.form_submit_button("ANALYSE SEVERITY", type="primary", width="stretch")

    with right:
        st.markdown("#### Predicted Severity Result")
        if submitted or "last_sev_pred" in st.session_state:
            if submitted:
                raw_row = pd.DataFrame([{
                    "collision_year": sel_year,
                    "month": sel_month,
                    "hour": sel_hour,
                    "is_weekend": 1 if sel_day in {"Saturday", "Sunday"} else 0,
                    "speed_limit_clean": sel_speed,
                    "day_name": sel_day,
                    "road_type_label": sel_road,
                    "first_road_class_label": sel_class,
                    "junction_detail_label": sel_jdet,
                    "junction_control_label": sel_jctrl,
                    "light_label": sel_light,
                    "weather_label": sel_weather,
                    "road_surface_label": sel_surface,
                    "area_type_label": sel_area,
                    "region_label": sel_region,
                    "pedestrian_crossing": 0,
                    "carriageway_hazards": 0,
                    "trunk_road_flag": 2,
                }])
                eng = engineer_classification_features(raw_row)[bundle["feature_columns"]]
                X_t = prep.transform(eng)
                pred_label = str(bundle["model"].predict(X_t)[0])
                proba = bundle["model"].predict_proba(X_t)[0]
                st.session_state["last_sev_pred"] = {
                    "label": pred_label,
                    "proba": {str(c): float(p) for c, p in zip(class_labels, proba)},
                }

            res = st.session_state["last_sev_pred"]
            pred_label = res["label"]
            accent = SEVERITY_COLORS.get(pred_label, COLORS["royal_blue"])
            icon_map = {"Fatal": "🔴", "Serious": "🟠", "Slight": "🟢"}

            st.markdown(
                f"""
                <div style="background:#FFFFFF; border:2px solid {accent}; border-radius:14px;
                            padding:20px; text-align:center; margin-bottom:12px;">
                    <div style="font-size:0.78rem; font-weight:700; text-transform:uppercase; color:{COLORS['muted']};">
                        Predicted Historical Severity Category
                    </div>
                    <div style="font-size:2.2rem; font-weight:800; color:{accent}; margin:4px 0;">
                        {icon_map.get(pred_label, '')} {pred_label}
                    </div>
                    <div style="font-size:0.82rem; color:{COLORS['slate']};">
                        Model: <strong>{model_name}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            proba_map = res.get("proba", {})
            if proba_map:
                order = [c for c in ["Slight", "Serious", "Fatal"] if c in proba_map]
                fig_p = go.Figure(
                    go.Bar(
                        x=[proba_map[c] * 100 for c in order],
                        y=order,
                        orientation="h",
                        marker_color=[SEVERITY_COLORS.get(c, COLORS["slate"]) for c in order],
                        text=[f"{proba_map[c]*100:.1f}%" for c in order],
                        textposition="auto",
                    )
                )
                fig_p.update_layout(
                    title="Class Probability Distribution",
                    xaxis=dict(title="Probability (%)", range=[0, 100]),
                    yaxis_title="", height=220, **PLOTLY_BASE_LAYOUT,
                )
                st.plotly_chart(fig_p, width="stretch")
        else:
            st.info("Configure circumstances on the left and click **ANALYSE SEVERITY**.")

        # Confusion matrix & per-class metrics
        if "confusion_matrix" in ev and "labels" in ev:
            st.plotly_chart(
                chart_confusion_matrix(ev["confusion_matrix"], ev["labels"], title="Confusion Matrix (Untouched Test Set)", height=290),
                width="stretch",
            )
        if pc:
            st.dataframe(
                pd.DataFrame([
                    {
                        "Class": cls,
                        "Precision": f"{pc[cls]['precision']:.3f}",
                        "Recall": f"{pc[cls]['recall']:.3f}",
                        "F1-Score": f"{pc[cls]['f1']:.3f}",
                        "Support": f"{pc[cls]['support']:,}",
                    }
                    for cls in ["Fatal", "Serious", "Slight"] if cls in pc
                ]),
                hide_index=True, width="stretch",
            )

    st.warning(clf.get("limitations", ""))
    render_disclaimer()
