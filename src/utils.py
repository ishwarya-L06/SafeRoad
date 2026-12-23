"""Shared Streamlit utilities: cached data/model loading, global filtering, UI helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from src.config import (
    APP_NAME,
    APP_TAGLINE,
    APP_VERSION,
    BEST_CLASSIFICATION_MODEL_PATH,
    BEST_CLUSTERING_MODEL_PATH,
    BEST_REGRESSION_MODEL_PATH,
    CLEANED_PARQUET_PATH,
    COLORS,
    DISCLAIMER,
    METRICS_DIR,
    RAW_DATA_PATH,
    REPORTS_DIR,
    UNIFIED_MODEL_METRICS_PATH,
)

FILTER_KEYS = {
    "years": "filter_years",
    "severities": "filter_severities",
    "road_types": "filter_road_types",
    "regions": "filter_regions",
    "weather": "filter_weather",
    "lighting": "filter_lighting",
}


@st.cache_data(show_spinner="Loading SafeRoad collision dataset…")
def load_dataset() -> pd.DataFrame:
    """Load the cleaned parquet dataset (fast); fallback to raw CSV if needed."""
    if CLEANED_PARQUET_PATH.exists():
        return pd.read_parquet(CLEANED_PARQUET_PATH)
    if RAW_DATA_PATH.exists():
        from src.preprocessing import clean_collisions_dataframe

        raw_df = pd.read_csv(RAW_DATA_PATH, low_memory=False)
        cleaned_df, _ = clean_collisions_dataframe(raw_df)
        return cleaned_df
    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_json_file(path_str: str) -> dict[str, Any] | None:
    path = Path(path_str)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner=False)
def load_joblib_model(path_str: str) -> Any | None:
    path = Path(path_str)
    if not path.exists():
        return None
    return joblib.load(path)


def load_all_metrics() -> dict[str, Any]:
    """Load saved genuine evaluation metrics for the final optimized ML models."""
    unified = load_json_file(str(UNIFIED_MODEL_METRICS_PATH)) or {}
    return {
        "regression": load_json_file(str(METRICS_DIR / "regression_metrics.json")) or unified.get("regression"),
        "classification": load_json_file(str(METRICS_DIR / "classification_metrics.json")) or unified.get("classification"),
        "clustering": load_json_file(str(METRICS_DIR / "clustering_metrics.json")) or unified.get("clustering"),
        "data_quality": load_json_file(str(REPORTS_DIR / "data_quality_report.json")),
        "eda": load_json_file(str(REPORTS_DIR / "eda_summary.json")),
    }


def get_filter_options(df: pd.DataFrame) -> dict[str, list[Any]]:
    """Compute available options for global sidebar filters."""
    if df.empty:
        return {k: [] for k in FILTER_KEYS}

    years = sorted(df["collision_year"].dropna().astype(int).unique().tolist())
    severities = (
        sorted(df["severity_label"].dropna().astype(str).unique().tolist(),
               key=lambda x: {"Fatal": 0, "Serious": 1, "Slight": 2}.get(x, 9))
        if "severity_label" in df.columns
        else []
    )
    road_types = (
        sorted(df["road_type_label"].dropna().astype(str).unique().tolist())
        if "road_type_label" in df.columns
        else []
    )
    regions = (
        sorted(df["region_label"].dropna().astype(str).unique().tolist())
        if "region_label" in df.columns
        else []
    )
    weather = (
        sorted(df["weather_label"].dropna().astype(str).unique().tolist())
        if "weather_label" in df.columns
        else []
    )
    lighting = (
        sorted(df["light_label"].dropna().astype(str).unique().tolist())
        if "light_label" in df.columns
        else []
    )
    return {
        "years": years,
        "severities": severities,
        "road_types": road_types,
        "regions": regions,
        "weather": weather,
        "lighting": lighting,
    }


def init_filter_state(options: dict[str, list[Any]]) -> None:
    """Initialise global filter state in session_state."""
    for key, state_key in FILTER_KEYS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = list(options[key])


def reset_filters(options: dict[str, list[Any]]) -> None:
    """Reset all global filters to include all records."""
    for key, state_key in FILTER_KEYS.items():
        st.session_state[state_key] = list(options[key])


def get_current_filters(options: dict[str, list[Any]]) -> dict[str, list[Any]]:
    """Return the active filter selections dictionary."""
    init_filter_state(options)
    return {key: st.session_state[state_key] for key, state_key in FILTER_KEYS.items()}


def get_filtered_data(df: pd.DataFrame, filters: dict[str, list[Any]]) -> pd.DataFrame:
    """
    Apply shared global filters cleanly using vectorised boolean masks.
    Used consistently across all dashboard pages, charts, maps, and insights.
    """
    if df.empty:
        return df

    mask = pd.Series(True, index=df.index)

    years = filters.get("years")
    if years is not None:
        if len(years) == 0:
            return df.iloc[0:0]
        if len(years) < df["collision_year"].nunique():
            mask &= df["collision_year"].isin(years)

    col_map = [
        ("severities", "severity_label"),
        ("road_types", "road_type_label"),
        ("regions", "region_label"),
        ("weather", "weather_label"),
        ("lighting", "light_label"),
    ]
    for fkey, col in col_map:
        selected = filters.get(fkey)
        if col in df.columns and selected is not None:
            if len(selected) == 0:
                return df.iloc[0:0]
            total_cats = df[col].nunique(dropna=True)
            if len(selected) < total_cats:
                mask &= df[col].astype(str).isin(selected)

    return df.loc[mask]


def summarize_active_filters(filters: dict[str, list[Any]], options: dict[str, list[Any]]) -> list[str]:
    """Produce concise human-readable tags for non-default filters."""
    tags: list[str] = []
    labels = {
        "years": "Years",
        "severities": "Severity",
        "road_types": "Road Type",
        "regions": "Region",
        "weather": "Weather",
        "lighting": "Lighting",
    }
    for key, label in labels.items():
        sel = filters.get(key, [])
        all_opts = options.get(key, [])
        if not all_opts:
            continue
        if len(sel) == 0:
            tags.append(f"{label}: None")
        elif len(sel) < len(all_opts):
            if len(sel) <= 2:
                tags.append(f"{label}: {', '.join(str(x) for x in sel)}")
            else:
                tags.append(f"{label}: {len(sel)}/{len(all_opts)} selected")
    return tags


def road_shield_svg(size: int = 38) -> str:
    """Custom inline SVG logo combining a protective shield and converging road."""
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<path d="M24 4L7 10.5V22.8C7 33.4 14.3 41.6 24 44.5C33.7 41.6 41 33.4 41 22.8V10.5L24 4Z" '
        'fill="#14243A" stroke="#38BDF8" stroke-width="2.4" stroke-linejoin="round"/>'
        '<path d="M16 37L21.5 14H26.5L32 37" fill="#0B1220" stroke="#14B8A6" stroke-width="1.8" stroke-linejoin="round"/>'
        '<line x1="24" y1="17" x2="24" y2="21" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round"/>'
        '<line x1="24" y1="25" x2="24" y2="29" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round"/>'
        '<line x1="24" y1="33" x2="24" y2="36" stroke="#38BDF8" stroke-width="2" stroke-linecap="round"/>'
        '</svg>'
    )


def inject_global_css() -> None:
    """Inject premium government-intelligence CSS styling."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }}

        /* Main background */
        .stApp {{
            background-color: {COLORS['light_bg']};
        }}

        /* Hide default Streamlit chrome & auto-generated multipage sidebar nav */
        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}
        [data-testid="stSidebarNav"],
        [data-testid="stSidebarNavSeparator"],
        [data-testid="stSidebarNavItems"] {{
            display: none !important;
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background-color: {COLORS['navy']};
            border-right: 1px solid #1E293B;
        }}
        section[data-testid="stSidebar"] * {{
            color: #E2E8F0 !important;
        }}
        section[data-testid="stSidebar"] .stMultiSelect span[data-baseweb="tag"] {{
            background-color: {COLORS['royal_blue']} !important;
            color: #FFFFFF !important;
        }}
        section[data-testid="stSidebar"] div[data-baseweb="select"] > div {{
            background-color: {COLORS['dark_blue']} !important;
            border-color: #2A3F5F !important;
            color: #F8FAFC !important;
        }}
        section[data-testid="stSidebar"] button {{
            background-color: {COLORS['dark_blue']} !important;
            border: 1px solid #2A3F5F !important;
            color: #F8FAFC !important;
            border-radius: 8px !important;
        }}
        section[data-testid="stSidebar"] button:hover {{
            background-color: {COLORS['royal_blue']} !important;
            border-color: {COLORS['royal_blue']} !important;
        }}
        /* Dark theme for sidebar expander & code blocks so no jarring white boxes appear */
        section[data-testid="stSidebar"] [data-testid="stExpander"],
        section[data-testid="stSidebar"] details,
        section[data-testid="stSidebar"] details summary,
        section[data-testid="stSidebar"] [data-testid="stExpanderDetails"] {{
            background-color: {COLORS['dark_blue']} !important;
            border-color: #2A3F5F !important;
            border-radius: 8px !important;
            color: #F8FAFC !important;
        }}
        section[data-testid="stSidebar"] pre,
        section[data-testid="stSidebar"] code {{
            background-color: {COLORS['dark_blue']} !important;
            color: #E2E8F0 !important;
        }}
        /* Radio nav items */
        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            padding: 8px 12px;
            border-radius: 8px;
            margin-bottom: 2px;
            transition: background-color 0.15s ease;
            cursor: pointer;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background-color: {COLORS['dark_blue']};
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
            background-color: {COLORS['royal_blue']} !important;
            font-weight: 600;
        }}

        /* Top hero card */
        .sr-hero {{
            background: linear-gradient(135deg, {COLORS['navy']} 0%, {COLORS['dark_blue']} 100%);
            color: #FFFFFF;
            border-radius: 16px;
            padding: 28px 32px;
            margin-bottom: 20px;
            border: 1px solid #1E3A5F;
            box-shadow: 0 8px 24px rgba(11, 18, 32, 0.12);
        }}
        .sr-hero h1 {{
            color: #FFFFFF;
            font-size: 2rem;
            font-weight: 800;
            margin: 0 0 8px 0;
            letter-spacing: -0.02em;
        }}
        .sr-hero p {{
            color: #CBD5E1;
            font-size: 1.0rem;
            margin: 0 0 16px 0;
            max-width: 780px;
            line-height: 1.5;
        }}
        .sr-pill {{
            display: inline-block;
            background: rgba(56, 189, 248, 0.14);
            color: #7DD3FC;
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 999px;
            padding: 4px 12px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 8px;
            margin-bottom: 6px;
        }}
        .sr-meta-chip {{
            display: inline-block;
            background: rgba(255, 255, 255, 0.08);
            color: #E2E8F0;
            border-radius: 8px;
            padding: 6px 12px;
            font-size: 0.80rem;
            margin-right: 8px;
            margin-top: 8px;
        }}

        /* Page header */
        .sr-page-header {{
            background: #FFFFFF;
            border: 1px solid {COLORS['border']};
            border-left: 5px solid {COLORS['royal_blue']};
            border-radius: 12px;
            padding: 18px 24px;
            margin-bottom: 18px;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }}
        .sr-page-header h2 {{
            margin: 0 0 4px 0;
            color: {COLORS['text']};
            font-size: 1.55rem;
            font-weight: 700;
        }}
        .sr-page-header p {{
            margin: 0;
            color: {COLORS['muted']};
            font-size: 0.94rem;
        }}

        /* KPI cards */
        .sr-kpi {{
            background: #FFFFFF;
            border: 1px solid {COLORS['border']};
            border-radius: 12px;
            padding: 16px 18px;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            height: 100%;
        }}
        .sr-kpi-label {{
            font-size: 0.76rem;
            font-weight: 600;
            color: {COLORS['muted']};
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 6px;
        }}
        .sr-kpi-value {{
            font-size: 1.65rem;
            font-weight: 800;
            color: {COLORS['text']};
            line-height: 1.15;
            margin-bottom: 4px;
        }}
        .sr-kpi-sub {{
            font-size: 0.78rem;
            color: {COLORS['slate']};
        }}

        /* White content cards */
        .sr-card {{
            background: #FFFFFF;
            border: 1px solid {COLORS['border']};
            border-radius: 12px;
            padding: 18px 20px;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            margin-bottom: 14px;
        }}

        /* Insight cards */
        .sr-insight {{
            background: #FFFFFF;
            border: 1px solid {COLORS['border']};
            border-radius: 12px;
            padding: 16px 18px;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
            height: 100%;
            margin-bottom: 12px;
        }}
        .sr-insight-metric {{
            font-size: 1.25rem;
            font-weight: 800;
            margin: 2px 0 6px 0;
        }}
        .sr-insight-title {{
            font-size: 0.85rem;
            font-weight: 700;
            color: {COLORS['text']};
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }}
        .sr-insight-desc {{
            font-size: 0.86rem;
            color: {COLORS['muted']};
            line-height: 1.45;
            margin: 0;
        }}

        /* Filter banner */
        .sr-filter-bar {{
            background: #FFFFFF;
            border: 1px solid {COLORS['border']};
            border-radius: 10px;
            padding: 10px 16px;
            margin-bottom: 16px;
            font-size: 0.85rem;
            color: {COLORS['muted']};
        }}
        .sr-filter-chip {{
            display: inline-block;
            background: #EFF6FF;
            color: {COLORS['royal_blue']};
            border: 1px solid #BFDBFE;
            border-radius: 999px;
            padding: 2px 10px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-left: 6px;
        }}

        /* Disclaimer banner */
        .sr-disclaimer {{
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 4px solid {COLORS['orange']};
            border-radius: 10px;
            padding: 12px 16px;
            color: #78350F;
            font-size: 0.84rem;
            margin-top: 14px;
            line-height: 1.45;
        }}

        /* Section title */
        .sr-section-title {{
            font-size: 1.15rem;
            font-weight: 700;
            color: {COLORS['text']};
            margin: 18px 0 10px 0;
            padding-bottom: 6px;
            border-bottom: 2px solid {COLORS['border']};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, accent: str = COLORS["royal_blue"]) -> None:
    st.markdown(
        f"""
        <div class="sr-page-header" style="border-left-color:{accent};">
            <h2>{title}</h2>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str, accent: str = COLORS["royal_blue"], icon: str = "") -> None:
    prefix = f"{icon} " if icon else ""
    st.markdown(
        f"""
        <div class="sr-kpi" style="border-top: 4px solid {accent};">
            <div class="sr-kpi-label">{prefix}{label}</div>
            <div class="sr-kpi-value">{value}</div>
            <div class="sr-kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_insight_card(insight: dict[str, Any]) -> None:
    accent = insight.get("accent", COLORS["royal_blue"])
    icon = insight.get("icon", "📊")
    title = insight.get("title", "Insight")
    metric = insight.get("metric", "")
    desc = insight.get("description", "")
    st.markdown(
        f"""
        <div class="sr-insight" style="border-left: 4px solid {accent};">
            <div class="sr-insight-title">{icon} {title}</div>
            <div class="sr-insight-metric" style="color:{accent};">{metric}</div>
            <p class="sr-insight-desc">{desc}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_filter_banner(filtered_count: int, total_count: int, active_tags: list[str]) -> None:
    pct = (filtered_count / total_count * 100) if total_count > 0 else 0.0
    if active_tags:
        chips = "".join(f'<span class="sr-filter-chip">{t}</span>' for t in active_tags)
    else:
        chips = '<span class="sr-filter-chip" style="background:#ECFDF5;color:#0F766E;border-color:#99F6E4;">All Records Selected</span>'
    st.markdown(
        f"""
        <div class="sr-filter-bar">
            <strong>Showing {filtered_count:,} of {total_count:,} records</strong> ({pct:.1f}%) {chips}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    st.markdown(
        f"""
        <div class="sr-disclaimer">
            <strong>⚠ Historical Data Disclaimer:</strong> {DISCLAIMER}
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_sidebar_brand_html(year_range: str, record_count: int) -> str:
    return (
        '<div style="padding:4px 0 12px 0; border-bottom:1px solid #1E293B; margin-bottom:12px;">'
        '<div style="display:flex; align-items:center; gap:10px;">'
        f'{road_shield_svg(34)}'
        '<div>'
        f'<div style="font-size:1.22rem; font-weight:800; letter-spacing:0.06em; color:#FFFFFF; line-height:1.1;">{APP_NAME}</div>'
        f'<div style="font-size:0.72rem; color:#94A3B8;">{APP_TAGLINE}</div>'
        '</div>'
        '</div>'
        '<div style="margin-top:10px; font-size:0.73rem; color:#94A3B8; line-height:1.5;">'
        f'Dataset: <strong style="color:#E2E8F0;">{year_range}</strong> &nbsp;|&nbsp; '
        f'<strong style="color:#E2E8F0;">{record_count:,}</strong> records &nbsp;|&nbsp; v{APP_VERSION}'
        '</div>'
        '</div>'
    )


def model_status_summary() -> dict[str, bool]:
    return {
        "regression": BEST_REGRESSION_MODEL_PATH.exists(),
        "classification": BEST_CLASSIFICATION_MODEL_PATH.exists(),
        "clustering": BEST_CLUSTERING_MODEL_PATH.exists(),
    }
