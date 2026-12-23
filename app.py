"""SafeRoad – Road Safety Intelligence Platform (Main Streamlit Entry Point)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

st.set_page_config(
    page_title="SafeRoad – Road Safety Intelligence Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from pages import (
    accident_analytics,
    accident_clustering,
    dataset_explorer,
    model_performance,
    overview,
    project_overview,
    severity_classification,
    trend_prediction,
)
from src.config import APP_VERSION
from src.utils import (
    FILTER_KEYS,
    get_current_filters,
    get_filter_options,
    get_filtered_data,
    get_sidebar_brand_html,
    init_filter_state,
    inject_global_css,
    load_all_metrics,
    load_dataset,
    reset_filters,
    summarize_active_filters,
)

PAGES = {
    "Overview": ("🏠 Overview", overview.render),
    "Accident Analytics": ("📊 Accident Analytics", accident_analytics.render),
    "Trend Prediction": ("📈 Trend Prediction", trend_prediction.render),
    "Severity Classification": ("🎯 Severity Classification", severity_classification.render),
    "Accident Clustering": ("🧩 Accident Clustering", accident_clustering.render),
    "Model Performance": ("⚖️ Model Performance", model_performance.render),
    "Dataset Explorer": ("🔍 Dataset Explorer", dataset_explorer.render),
    "Project Overview": ("🎓 Project Overview", project_overview.render),
}


def main() -> None:
    inject_global_css()

    df = load_dataset()
    if df.empty:
        st.error(
            "Dataset not found! Ensure `data/collisions.csv` exists and run "
            "`python run_pipeline.py` to generate cleaned outputs and trained models."
        )
        return

    metrics = load_all_metrics()
    options = get_filter_options(df)
    init_filter_state(options)

    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Overview"

    yr_min = int(df["collision_year"].min())
    yr_max = int(df["collision_year"].max())
    year_range_str = f"{yr_min}–{yr_max}"

    with st.sidebar:
        st.markdown(get_sidebar_brand_html(year_range_str, len(df)), unsafe_allow_html=True)

        st.markdown("##### Navigation")
        page_keys = list(PAGES.keys())
        current_idx = page_keys.index(st.session_state["active_page"]) if st.session_state["active_page"] in page_keys else 0
        chosen_page = st.radio(
            "Navigation",
            options=page_keys,
            index=current_idx,
            format_func=lambda k: PAGES[k][0],
            label_visibility="collapsed",
        )
        st.session_state["active_page"] = chosen_page

        st.markdown("---")
        st.markdown("##### Global Data Filters")

        if st.button("↺ Reset All Filters", width="stretch"):
            reset_filters(options)
            st.rerun()

        st.multiselect("Accident Year", options=options["years"], key=FILTER_KEYS["years"])
        st.multiselect("Accident Severity", options=options["severities"], key=FILTER_KEYS["severities"])
        st.multiselect("Road Type", options=options["road_types"], key=FILTER_KEYS["road_types"])

        with st.expander("More Filters (Region / Weather / Lighting)", expanded=False):
            st.multiselect("Police Force / Region", options=options["regions"], key=FILTER_KEYS["regions"])
            if options["weather"]:
                st.multiselect("Weather Condition", options=options["weather"], key=FILTER_KEYS["weather"])
            if options["lighting"]:
                st.multiselect("Lighting Condition", options=options["lighting"], key=FILTER_KEYS["lighting"])

        filters = get_current_filters(options)
        df_filtered = get_filtered_data(df, filters)
        active_tags = summarize_active_filters(filters, options)

        st.caption(f"Filtered: **{len(df_filtered):,}** / **{len(df):,}** records")
        st.markdown("---")
        st.markdown(
            f'<div style="font-size:0.72rem; color:#94A3B8; line-height:1.45;">'
            f'<strong style="color:#FBBF24;">⚠ Disclaimer:</strong><br/>'
            f'Historical Data Analytics – Not Real-Time Crash Prediction.<br/><br/>'
            f'SafeRoad Platform v{APP_VERSION}</div>',
            unsafe_allow_html=True,
        )

    # Dispatch active page
    _, render_fn = PAGES[st.session_state["active_page"]]
    render_fn(df, df_filtered, active_tags, metrics)


if __name__ == "__main__":
    main()
