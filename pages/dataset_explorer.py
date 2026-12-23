"""Dataset Explorer page – paginated, searchable, downloadable, cached."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
import streamlit as st

from src.config import COLUMN_DESCRIPTIONS, COLORS, REPORTS_DIR
from src.utils import render_disclaimer, render_filter_banner, render_kpi_card, render_page_header


def render(
    df_full: pd.DataFrame,
    df_filtered: pd.DataFrame,
    active_tags: list[str],
    metrics: dict[str, Any],
) -> None:
    render_page_header(
        "🔍 Dataset Explorer",
        "Inspect schema, data quality reports, missing values, duplicates, and browse paginated filtered collision records.",
        accent=COLORS["cyan"],
    )
    render_filter_banner(len(df_filtered), len(df_full), active_tags)

    dq = metrics.get("data_quality") or {}
    dup = dq.get("duplicates") or {}
    cs = dq.get("cleaning_summary") or {}

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Raw Rows × Cols", f"{cs.get('rows_raw', len(df_full)):,}", f"{cs.get('columns_raw', df_full.shape[1])} original columns", COLORS["royal_blue"], "🗃️")
    with k2:
        render_kpi_card("Year Range", f"{cs.get('year_min', '')}–{cs.get('year_max', '')}", f"{cs.get('date_min', '')} to {cs.get('date_max', '')}", COLORS["teal"], "📅")
    with k3:
        render_kpi_card("Exact Duplicates", f"{dup.get('exact_duplicate_rows', 0):,}", f"ID dups: {dup.get('duplicate_collision_index', 0):,}", COLORS["orange"], "♻️")
    with k4:
        render_kpi_card("Valid Coordinates", f"{cs.get('valid_coord_rows', 0):,}", f"{cs.get('invalid_coord_rows', 0):,} missing/outside UK", COLORS["dark_blue"], "📍")

    tab_browse, tab_schema, tab_missing = st.tabs(
        ["Paginated Data Browser", "Schema & Column Descriptions", "Missing & Sentinel Report"]
    )

    with tab_browse:
        if df_filtered.empty:
            st.warning("No records match the current filters.")
        else:
            default_cols = [
                c for c in [
                    "collision_index", "date", "time", "collision_year", "day_name",
                    "severity_label", "region_label", "road_type_label", "speed_limit_label",
                    "weather_label", "light_label", "road_surface_label",
                    "number_of_vehicles", "number_of_casualties", "latitude", "longitude",
                ]
                if c in df_filtered.columns
            ]
            c_s, c_p = st.columns([2, 1])
            with c_s:
                selected_cols = st.multiselect(
                    "Columns to display",
                    options=list(df_filtered.columns),
                    default=default_cols,
                )
            with c_p:
                page_size = st.selectbox("Rows per page", [25, 50, 100, 250], index=1)

            if not selected_cols:
                st.info("Select at least one column to display.")
            else:
                total_pages = max(1, math.ceil(len(df_filtered) / page_size))
                page_num = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)
                start = (int(page_num) - 1) * page_size
                end = min(len(df_filtered), start + page_size)
                st.caption(f"Showing rows **{start + 1:,}–{end:,}** of **{len(df_filtered):,}** filtered records (Page {page_num} of {total_pages:,}).")
                st.dataframe(df_filtered[selected_cols].iloc[start:end], width="stretch", hide_index=True)

                # Safe capped CSV download for browser performance
                dl_cap = min(len(df_filtered), 50_000)
                csv_bytes = df_filtered[selected_cols].head(dl_cap).to_csv(index=False).encode("utf-8")
                dl_label = (
                    f"Download Filtered Sample CSV ({dl_cap:,} rows)"
                    if len(df_filtered) > dl_cap
                    else f"Download Filtered CSV ({dl_cap:,} rows)"
                )
                st.download_button(
                    label=dl_label,
                    data=csv_bytes,
                    file_name="saferoad_filtered_collisions.csv",
                    mime="text/csv",
                )

    with tab_schema:
        search_q = st.text_input("Search column name or description", "").strip().lower()
        schema_rows = []
        for col in df_full.columns:
            desc = COLUMN_DESCRIPTIONS.get(col, "Derived / engineered column created during preprocessing.")
            if search_q and search_q not in col.lower() and search_q not in desc.lower():
                continue
            schema_rows.append({
                "Column": col,
                "Dtype": str(df_full[col].dtype),
                "Unique Values": int(df_full[col].nunique(dropna=True)),
                "Description": desc,
            })
        st.dataframe(pd.DataFrame(schema_rows), hide_index=True, width="stretch", height=460)

    with tab_missing:
        mv_path = REPORTS_DIR / "missing_value_report.csv"
        if mv_path.exists():
            mv_df = pd.read_csv(mv_path)
            st.markdown(
                "In UK STATS19 records, **`-1`** represents *missing / out of range / not applicable* "
                "(not a literal numerical measurement). Both explicit `NaN` counts and `-1` sentinel counts are reported below."
            )
            st.dataframe(mv_df, hide_index=True, width="stretch", height=460)
        else:
            st.info("Missing-value report not generated yet. Run `python run_pipeline.py`.")

    render_disclaimer()
