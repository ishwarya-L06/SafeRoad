"""Overview Dashboard – primary landing screen for SafeRoad."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.config import COLORS
from src.insights import generate_overview_findings
from src.utils import (
    render_disclaimer,
    render_filter_banner,
    render_insight_card,
    render_kpi_card,
)
from src.visualizations import (
    chart_day_of_week,
    chart_geo_map,
    chart_hour_of_day,
    chart_monthly_trend,
    chart_road_type,
    chart_severity_donut,
    chart_speed_limit,
    chart_condition_bar,
    chart_year_month_heatmap,
)


def render(
    df_full: pd.DataFrame,
    df_filtered: pd.DataFrame,
    active_tags: list[str],
    metrics: dict[str, Any],
) -> None:
    # Determine dataset metadata dynamically
    yr_min = int(df_full["collision_year"].min()) if not df_full.empty else 0
    yr_max = int(df_full["collision_year"].max()) if not df_full.empty else 0
    total_all = len(df_full)
    trained_dt = "Not trained"
    for mkey in ["classification", "regression", "clustering"]:
        m = metrics.get(mkey)
        if m and m.get("trained_at_utc"):
            trained_dt = m["trained_at_utc"][:10]
            break

    # A. HERO SECTION (clean dark navy header, no decorative HTML/SVG container)
    st.markdown(
        '<div class="sr-hero">'
        '<h1>Road Safety Intelligence Dashboard</h1>'
        '<p>Transforming historical UK road accident records into meaningful insights through '
        'Machine Learning, predictive trend analytics, and unsupervised pattern discovery.</p>'
        '<div>'
        '<span class="sr-pill">📊 Historical Accident Analytics</span>'
        '<span class="sr-pill">🤖 Machine Learning Predictions</span>'
        '<span class="sr-pill">🧩 Road Safety Pattern Discovery</span>'
        '</div>'
        '<div>'
        f'<span class="sr-meta-chip">📅 Dataset: <strong>{yr_min}–{yr_max}</strong></span>'
        f'<span class="sr-meta-chip">📁 Records: <strong>{total_all:,}</strong></span>'
        f'<span class="sr-meta-chip">🧠 Models Trained: <strong>{trained_dt}</strong></span>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    render_filter_banner(len(df_filtered), total_all, active_tags)

    if df_filtered.empty:
        st.warning("No accident records match the current global filters. Click **Reset All Filters** in the sidebar.")
        render_disclaimer()
        return

    # B. KPI CARDS (6 dynamic KPIs)
    n = len(df_filtered)
    sev_vc = df_filtered["severity_label"].astype(str).value_counts() if "severity_label" in df_filtered.columns else pd.Series(dtype=int)
    fatal = int(sev_vc.get("Fatal", 0))
    serious = int(sev_vc.get("Serious", 0))
    slight = int(sev_vc.get("Slight", 0))
    casualties = int(df_filtered["number_of_casualties"].sum()) if "number_of_casualties" in df_filtered.columns else 0
    vehicles = int(df_filtered["number_of_vehicles"].sum()) if "number_of_vehicles" in df_filtered.columns else 0

    kcols = st.columns(6)
    with kcols[0]:
        render_kpi_card("Total Records", f"{n:,}", f"{n/total_all*100:.1f}% of dataset" if total_all else "", COLORS["royal_blue"], "📋")
    with kcols[1]:
        render_kpi_card("Fatal Accidents", f"{fatal:,}", f"{fatal/n*100:.2f}% share", COLORS["red"], "🔴")
    with kcols[2]:
        render_kpi_card("Serious Accidents", f"{serious:,}", f"{serious/n*100:.1f}% share", COLORS["orange"], "🟠")
    with kcols[3]:
        render_kpi_card("Slight Accidents", f"{slight:,}", f"{slight/n*100:.1f}% share", COLORS["teal"], "🟢")
    with kcols[4]:
        render_kpi_card("Total Casualties", f"{casualties:,}", f"{casualties/n:.2f} per collision", COLORS["dark_blue"], "🩺")
    with kcols[5]:
        render_kpi_card("Vehicles Involved", f"{vehicles:,}", f"{vehicles/n:.2f} per collision", COLORS["cyan"], "🚗")

    # C. MAIN ANALYTICS SECTION
    st.markdown('<div class="sr-section-title">Historical Accident Analytics</div>', unsafe_allow_html=True)

    r1c1, r1c2 = st.columns([1.65, 1])
    with r1c1:
        st.plotly_chart(chart_monthly_trend(df_filtered, height=340), width="stretch")
    with r1c2:
        st.plotly_chart(chart_severity_donut(df_filtered, height=340), width="stretch")

    r2c1, r2c2, r2c3 = st.columns(3)
    with r2c1:
        st.plotly_chart(chart_day_of_week(df_filtered, height=310), width="stretch")
    with r2c2:
        st.plotly_chart(chart_road_type(df_filtered, height=310), width="stretch")
    with r2c3:
        st.plotly_chart(chart_speed_limit(df_filtered, height=310), width="stretch")

    r3c1, r3c2 = st.columns(2)
    with r3c1:
        st.plotly_chart(chart_hour_of_day(df_filtered, height=310), width="stretch")
    with r3c2:
        st.plotly_chart(chart_year_month_heatmap(df_filtered, height=310), width="stretch")

    if "weather_label" in df_filtered.columns and "light_label" in df_filtered.columns:
        r4c1, r4c2 = st.columns(2)
        with r4c1:
            st.plotly_chart(
                chart_condition_bar(df_filtered, "weather_label", "Collisions by Weather Condition", COLORS["cyan"], height=300, top_n=7),
                width="stretch",
            )
        with r4c2:
            st.plotly_chart(
                chart_condition_bar(df_filtered, "light_label", "Collisions by Lighting Condition", COLORS["dark_blue"], height=300, top_n=6),
                width="stretch",
            )

    # D. KEY FINDINGS SECTION (Dynamic Insights Engine)
    st.markdown('<div class="sr-section-title">Key Road Safety Findings</div>', unsafe_allow_html=True)
    findings = generate_overview_findings(df_filtered, metrics)
    if findings:
        f_cols = st.columns(3)
        for idx, ins in enumerate(findings):
            with f_cols[idx % 3]:
                render_insight_card(ins)

    # E. MACHINE LEARNING SUMMARY CARDS
    st.markdown('<div class="sr-section-title">Machine Learning Intelligence Summary</div>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)

    with m1:
        reg = metrics.get("regression")
        if reg:
            bm = reg.get("best_model_metrics", {})
            st.markdown(
                f"""
                <div class="sr-card" style="border-top:4px solid {COLORS['royal_blue']};">
                    <div style="font-weight:700; color:{COLORS['text']}; font-size:1.0rem;">📈 Accident Trend Prediction</div>
                    <div style="color:{COLORS['royal_blue']}; font-weight:700; margin:6px 0;">{reg.get('best_model')}</div>
                    <div style="font-size:0.86rem; color:{COLORS['muted']};">
                        Test RMSE: <strong>{bm.get('test_RMSE', 'N/A')}</strong> &nbsp;|&nbsp;
                        MAE: <strong>{bm.get('test_MAE', 'N/A')}</strong><br/>
                        R² Score: <strong>{bm.get('test_R2', 'N/A')}</strong> &nbsp;|&nbsp;
                        Holdout: {reg.get('test_period', '')}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("Trend Prediction: Model not trained.")
        if st.button("Open Trend Forecasting →", key="nav_trend", width="stretch"):
            st.session_state["active_page"] = "Trend Prediction"
            st.rerun()

    with m2:
        clf = metrics.get("classification")
        if clf:
            ev = clf.get("best_model_evaluation", {})
            st.markdown(
                f"""
                <div class="sr-card" style="border-top:4px solid {COLORS['orange']};">
                    <div style="font-weight:700; color:{COLORS['text']}; font-size:1.0rem;">🎯 Severity Classification</div>
                    <div style="color:{COLORS['orange']}; font-weight:700; margin:6px 0;">{clf.get('best_model')}</div>
                    <div style="font-size:0.86rem; color:{COLORS['muted']};">
                        Accuracy: <strong>{ev.get('accuracy', 0):.1%}</strong> &nbsp;|&nbsp;
                        Macro F1: <strong>{ev.get('macro_f1', 0):.3f}</strong><br/>
                        Test Set: <strong>{clf.get('test_records', 0):,}</strong> untouched rows
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("Severity Classification: Model not trained.")
        if st.button("Open Severity Classifier →", key="nav_sev", width="stretch"):
            st.session_state["active_page"] = "Severity Classification"
            st.rerun()

    with m3:
        clu = metrics.get("clustering")
        if clu:
            st.markdown(
                f"""
                <div class="sr-card" style="border-top:4px solid {COLORS['teal']};">
                    <div style="font-weight:700; color:{COLORS['text']}; font-size:1.0rem;">🧩 Accident Clustering</div>
                    <div style="color:{COLORS['teal']}; font-weight:700; margin:6px 0;">{clu.get('algorithm')} (K = {clu.get('best_k')})</div>
                    <div style="font-size:0.86rem; color:{COLORS['muted']};">
                        Silhouette: <strong>{clu.get('silhouette_score')}</strong> &nbsp;|&nbsp;
                        DBI: <strong>{clu.get('davies_bouldin_index')}</strong><br/>
                        Sample: <strong>{clu.get('observations_analysed', 0):,}</strong> historical records
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("Accident Clustering: Model not trained.")
        if st.button("Open Pattern Discovery →", key="nav_clu", width="stretch"):
            st.session_state["active_page"] = "Accident Clustering"
            st.rerun()

    # F. GEOGRAPHICAL PREVIEW
    st.markdown('<div class="sr-section-title">Geographical Collision Preview</div>', unsafe_allow_html=True)
    geo_c1, geo_c2 = st.columns([2.2, 1])
    with geo_c1:
        st.plotly_chart(
            chart_geo_map(
                df_filtered,
                color_col="severity_label",
                title="Historical Collision Locations (Randomly Sampled up to 4,000 points)",
                max_points=4000,
                height=380,
            ),
            width="stretch",
        )
    with geo_c2:
        st.markdown(
            f"""
            <div class="sr-card">
                <div style="font-weight:700; font-size:1.0rem; color:{COLORS['text']}; margin-bottom:8px;">
                    Top Observed Forces
                </div>
                <div style="font-size:0.82rem; color:{COLORS['muted']}; margin-bottom:10px;">
                    Unadjusted historical counts (not traffic-exposure-adjusted risk).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if "region_label" in df_filtered.columns:
            top_reg = df_filtered["region_label"].astype(str).value_counts().head(8).reset_index()
            top_reg.columns = ["Police Force / Region", "Records"]
            st.dataframe(top_reg, hide_index=True, width="stretch", height=240)
        if st.button("Explore Full Spatial Clustering →", key="nav_geo_clu", width="stretch"):
            st.session_state["active_page"] = "Accident Clustering"
            st.rerun()

    # G. PROJECT PURPOSE
    st.markdown('<div class="sr-section-title">Why SafeRoad?</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="sr-card" style="border-left: 4px solid {COLORS['teal']};">
            <p style="margin:0; color:{COLORS['text']}; font-size:0.95rem; line-height:1.6;">
                Road accidents affect individuals, families, and communities. <strong>SafeRoad</strong> uses
                historical UK STATS19 accident information to reveal patterns across time, road geometry,
                lighting, weather, and geography—supporting evidence-based road-safety planning and public awareness.
                Raw collision counts do not represent exposure-adjusted accident risk without traffic-volume data.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_disclaimer()
