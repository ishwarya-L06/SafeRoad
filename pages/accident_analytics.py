"""Detailed Accident Analytics page – respects shared global filters."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.config import COLORS
from src.insights import (
    generate_geographic_insights,
    generate_lighting_insights,
    generate_road_insights,
    generate_severity_insights,
    generate_temporal_insights,
    generate_weather_insights,
)
from src.utils import (
    render_disclaimer,
    render_filter_banner,
    render_insight_card,
    render_page_header,
)
from src.visualizations import (
    chart_condition_bar,
    chart_condition_severity_pct,
    chart_correlation_heatmap,
    chart_day_of_week,
    chart_hour_of_day,
    chart_road_type,
    chart_severity_donut,
    chart_speed_limit,
    chart_year_month_heatmap,
    chart_yearly_bars,
)


def render(
    df_full: pd.DataFrame,
    df_filtered: pd.DataFrame,
    active_tags: list[str],
    metrics: dict[str, Any],
) -> None:
    render_page_header(
        "📊 Accident Analytics",
        "Explore historical accident distributions across time, severity, road layout, weather, lighting, and regions.",
        accent=COLORS["teal"],
    )
    render_filter_banner(len(df_filtered), len(df_full), active_tags)

    if df_filtered.empty:
        st.warning("No records match the selected filters. Adjust or reset filters in the sidebar.")
        return

    tab_time, tab_road, tab_env, tab_geo, tab_corr = st.tabs(
        ["Temporal Patterns", "Road & Speed", "Weather, Lighting & Surface", "Regional Comparison", "Correlations"]
    )

    with tab_time:
        c1, c2 = st.columns([1.4, 1])
        with c1:
            st.plotly_chart(chart_yearly_bars(df_filtered), width="stretch")
        with c2:
            st.plotly_chart(chart_severity_donut(df_filtered), width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(chart_day_of_week(df_filtered), width="stretch")
        with c4:
            st.plotly_chart(chart_hour_of_day(df_filtered), width="stretch")

        st.plotly_chart(chart_year_month_heatmap(df_filtered, height=340), width="stretch")

        st.markdown("##### Dynamic Temporal & Severity Insights")
        t_ins = generate_temporal_insights(df_filtered)[:2] + generate_severity_insights(df_filtered)[:1]
        cols = st.columns(len(t_ins))
        for col, ins in zip(cols, t_ins):
            with col:
                render_insight_card(ins)

    with tab_road:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(chart_road_type(df_filtered), width="stretch")
        with c2:
            st.plotly_chart(chart_speed_limit(df_filtered), width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(
                chart_condition_severity_pct(df_filtered, "road_type_label", "Severity Composition by Road Type (%)"),
                width="stretch",
            )
        with c4:
            st.plotly_chart(
                chart_condition_severity_pct(df_filtered, "speed_limit_label", "Severity Composition by Speed Limit (%)"),
                width="stretch",
            )

        if "junction_detail_label" in df_filtered.columns:
            st.plotly_chart(
                chart_condition_bar(df_filtered, "junction_detail_label", "Collisions by Junction Detail", COLORS["orange"], top_n=10),
                width="stretch",
            )

        r_ins = generate_road_insights(df_filtered)
        if r_ins:
            cols = st.columns(len(r_ins))
            for col, ins in zip(cols, r_ins):
                with col:
                    render_insight_card(ins)

    with tab_env:
        c1, c2 = st.columns(2)
        with c1:
            if "weather_label" in df_filtered.columns:
                st.plotly_chart(
                    chart_condition_bar(df_filtered, "weather_label", "Collisions by Weather Condition", COLORS["cyan"]),
                    width="stretch",
                )
        with c2:
            if "weather_label" in df_filtered.columns:
                st.plotly_chart(
                    chart_condition_severity_pct(df_filtered, "weather_label", "Severity Share by Weather Condition (%)"),
                    width="stretch",
                )

        c3, c4 = st.columns(2)
        with c3:
            if "light_label" in df_filtered.columns:
                st.plotly_chart(
                    chart_condition_bar(df_filtered, "light_label", "Collisions by Lighting Condition", COLORS["dark_blue"]),
                    width="stretch",
                )
        with c4:
            if "road_surface_label" in df_filtered.columns:
                st.plotly_chart(
                    chart_condition_bar(df_filtered, "road_surface_label", "Collisions by Road Surface Condition", COLORS["teal"]),
                    width="stretch",
                )

        e_ins = generate_weather_insights(df_filtered) + generate_lighting_insights(df_filtered)
        if e_ins:
            cols = st.columns(len(e_ins))
            for col, ins in zip(cols, e_ins):
                with col:
                    render_insight_card(ins)

    with tab_geo:
        if "region_label" in df_filtered.columns:
            st.plotly_chart(
                chart_condition_bar(
                    df_filtered, "region_label",
                    "Top 15 Police Force Regions by Historical Collision Count (Exposure-Unadjusted)",
                    COLORS["royal_blue"], height=440, top_n=15,
                ),
                width="stretch",
            )
            st.info(
                "Exposure Note: Police forces covering large populations and busy road networks naturally record "
                "more collisions. Raw counts must not be interpreted as per-mile accident risk without traffic-volume data."
            )
        g_ins = generate_geographic_insights(df_filtered)
        for ins in g_ins:
            render_insight_card(ins)

    with tab_corr:
        c1, c2 = st.columns([1.4, 1])
        with c1:
            st.plotly_chart(chart_correlation_heatmap(df_filtered, height=400), width="stretch")
        with c2:
            st.markdown(
                f"""
                <div class="sr-card">
                    <h4 style="margin-top:0;">Reading the Correlation Matrix</h4>
                    <p style="font-size:0.9rem; color:{COLORS['muted']}; line-height:1.55;">
                        Pearson correlations summarize linear association among numerical fields in the
                        filtered subset. Note that <code>collision_severity</code> is coded
                        <code>1 = Fatal</code>, <code>2 = Serious</code>, <code>3 = Slight</code>, so a
                        negative correlation with <code>speed_limit</code> indicates slightly more severe
                        (lower-numbered) codes at higher posted speeds.
                    </p>
                    <p style="font-size:0.86rem; color:{COLORS['slate']}; margin-bottom:0;">
                        <strong>Correlation does not imply causation.</strong> Traffic exposure, road geometry,
                        and vehicle safety standards are unobserved confounders.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    render_disclaimer()
