"""Professional Academic Project Overview page for faculty & demonstrations."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.config import COLORS, TEAM_MEMBERS
from src.utils import render_disclaimer, render_page_header


def render(
    df_full: pd.DataFrame,
    df_filtered: pd.DataFrame,
    active_tags: list[str],
    metrics: dict[str, Any],
) -> None:
    render_page_header(
        "🎓 Project Overview – SafeRoad",
        "Academic documentation, problem statement, methodology, dataset provenance, team roles, limitations, and future scope.",
        accent=COLORS["royal_blue"],
    )

    dq = metrics.get("data_quality") or {}
    cs = dq.get("cleaning_summary") or {}
    raw_rows = cs.get("rows_raw", len(df_full))
    raw_cols = cs.get("columns_raw", 44)
    yr_range = f"{cs.get('year_min', 2021)}–{cs.get('year_max', 2025)}"

    # A. Project Introduction
    st.markdown('<div class="sr-section-title">A. Project Introduction</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="sr-card" style="border-left:4px solid {COLORS['royal_blue']};">
            <h4 style="margin:0 0 6px 0; color:{COLORS['text']};">SafeRoad – Road Accident Severity and Safety Analysis</h4>
            <p style="margin:0 0 8px 0; color:{COLORS['muted']}; line-height:1.6;">
                <strong>Social Cause:</strong> Road Safety and Injury Prevention.
            </p>
            <p style="margin:0; color:{COLORS['text']}; line-height:1.65;">
                <strong>Problem Statement:</strong> Road accidents are associated with road layout, weather,
                lighting, traffic, and vehicle conditions. Historical accident records can reveal patterns
                that support road-safety planning and public awareness. SafeRoad integrates exploratory analytics,
                time-series regression, supervised severity classification, and unsupervised pattern clustering
                inside an interactive decision-support dashboard.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # B. Project Objectives
    st.markdown('<div class="sr-section-title">B. Project Objectives</div>', unsafe_allow_html=True)
    objectives = [
        ("📊", "Analyse Historical Records", "Examine temporal, spatial, severity, and environmental distributions in UK STATS19 data."),
        ("📈", "Predict Numerical Trends", "Forecast monthly collision counts chronologically with time-aware validation."),
        ("🎯", "Classify Accident Severity", "Train leakage-free pre-outcome classifiers with balanced weighting and per-class recall."),
        ("🧩", "Discover Accident Patterns", "Cluster similar historical collision observations using K-Means and compare with DBSCAN."),
        ("💡", "Dynamic Insights Engine", "Generate deterministic, data-driven explanations that update live with global filters."),
        ("🛡️", "Road Safety Awareness", "Present transparent findings while clearly distinguishing counts from exposure-adjusted risk."),
    ]
    oc = st.columns(3)
    for i, (icon, title, desc) in enumerate(objectives):
        with oc[i % 3]:
            st.markdown(
                f"""
                <div class="sr-card" style="border-top:3px solid {COLORS['teal']}; min-height:125px;">
                    <div style="font-weight:700; color:{COLORS['text']}; margin-bottom:4px;">{icon} {title}</div>
                    <div style="font-size:0.86rem; color:{COLORS['muted']}; line-height:1.45;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # C. Proposed Methodology Flow (Clean single-line-packed SVG diagram — zero blank lines)
    st.markdown('<div class="sr-section-title">C. Proposed Methodology</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sr-card" style="text-align:center; overflow-x:auto;">'
        '<svg viewBox="0 0 920 265" width="100%" style="max-width:900px;" xmlns="http://www.w3.org/2000/svg">'
        '<defs><marker id="arr" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto">'
        '<path d="M0,0 L0,6 L9,3 z" fill="#64748B"/></marker></defs>'
        '<rect x="20" y="20" width="170" height="52" rx="10" fill="#0B1220"/>'
        '<text x="105" y="42" fill="#FFFFFF" font-size="12" font-weight="700" text-anchor="middle">Historical Dataset</text>'
        '<text x="105" y="59" fill="#94A3B8" font-size="10" text-anchor="middle">STATS19 (collisions.csv)</text>'
        '<line x1="190" y1="46" x2="230" y2="46" stroke="#64748B" stroke-width="2" marker-end="url(#arr)"/>'
        '<rect x="235" y="20" width="170" height="52" rx="10" fill="#14243A"/>'
        '<text x="320" y="42" fill="#FFFFFF" font-size="12" font-weight="700" text-anchor="middle">Data Preprocessing</text>'
        '<text x="320" y="59" fill="#94A3B8" font-size="10" text-anchor="middle">Audit, Clean, Encode, Scale</text>'
        '<line x1="405" y1="46" x2="445" y2="46" stroke="#64748B" stroke-width="2" marker-end="url(#arr)"/>'
        '<rect x="450" y="20" width="170" height="52" rx="10" fill="#14243A"/>'
        '<text x="535" y="42" fill="#FFFFFF" font-size="12" font-weight="700" text-anchor="middle">Exploratory Analysis</text>'
        '<text x="535" y="59" fill="#94A3B8" font-size="10" text-anchor="middle">Trends, Severity, Maps</text>'
        '<line x1="620" y1="46" x2="660" y2="46" stroke="#64748B" stroke-width="2" marker-end="url(#arr)"/>'
        '<rect x="665" y="20" width="215" height="52" rx="10" fill="#2563EB"/>'
        '<text x="772" y="42" fill="#FFFFFF" font-size="12" font-weight="700" text-anchor="middle">Feature Engineering</text>'
        '<text x="772" y="59" fill="#DBEAFE" font-size="10" text-anchor="middle">Zero-Leakage Tuning</text>'
        '<line x1="772" y1="72" x2="175" y2="122" stroke="#64748B" stroke-width="1.8" marker-end="url(#arr)"/>'
        '<line x1="772" y1="72" x2="460" y2="122" stroke="#64748B" stroke-width="1.8" marker-end="url(#arr)"/>'
        '<line x1="772" y1="72" x2="745" y2="122" stroke="#64748B" stroke-width="1.8" marker-end="url(#arr)"/>'
        '<rect x="55" y="125" width="240" height="56" rx="10" fill="#EFF6FF" stroke="#2563EB" stroke-width="2"/>'
        '<text x="175" y="148" fill="#1E3A8A" font-size="12" font-weight="700" text-anchor="middle">Member 1 · Regression</text>'
        '<text x="175" y="166" fill="#475569" font-size="10" text-anchor="middle">Optimized Ridge Regression</text>'
        '<rect x="340" y="125" width="240" height="56" rx="10" fill="#FFFBEB" stroke="#F59E0B" stroke-width="2"/>'
        '<text x="460" y="148" fill="#92400E" font-size="12" font-weight="700" text-anchor="middle">Member 2 · Classification</text>'
        '<text x="460" y="166" fill="#475569" font-size="10" text-anchor="middle">HistGradientBoostingClassifier</text>'
        '<rect x="625" y="125" width="240" height="56" rx="10" fill="#F0FDFA" stroke="#14B8A6" stroke-width="2"/>'
        '<text x="745" y="148" fill="#0F766E" font-size="12" font-weight="700" text-anchor="middle">Member 3 · Clustering</text>'
        '<text x="745" y="166" fill="#475569" font-size="10" text-anchor="middle">Optimized K-Means + PCA Viz</text>'
        '<line x1="175" y1="181" x2="430" y2="208" stroke="#64748B" stroke-width="1.8" marker-end="url(#arr)"/>'
        '<line x1="460" y1="181" x2="460" y2="208" stroke="#64748B" stroke-width="1.8" marker-end="url(#arr)"/>'
        '<line x1="745" y1="181" x2="490" y2="208" stroke="#64748B" stroke-width="1.8" marker-end="url(#arr)"/>'
        '<rect x="210" y="210" width="500" height="46" rx="10" fill="#0B1220"/>'
        '<text x="460" y="232" fill="#FFFFFF" font-size="13" font-weight="700" text-anchor="middle">Integrated Streamlit Dashboard · Global Filters · Dynamic Insights</text>'
        '<text x="460" y="247" fill="#38BDF8" font-size="10" text-anchor="middle">Evidence-Based Road Safety Planning &amp; Awareness</text>'
        '</svg></div>',
        unsafe_allow_html=True,
    )

    # D. Dataset Information
    st.markdown('<div class="sr-section-title">D. Dataset Information</div>', unsafe_allow_html=True)
    ds_col1, ds_col2 = st.columns(2)
    with ds_col1:
        st.markdown(
            f"""
            <div class="sr-card">
                <ul style="margin:0; padding-left:18px; line-height:1.8; color:{COLORS['text']}; font-size:0.92rem;">
                    <li><strong>Dataset Name:</strong> UK Road Safety Open Data (STATS19 Collisions)</li>
                    <li><strong>Source Agency:</strong> UK Department for Transport (DfT)</li>
                    <li><strong>Official URL:</strong> <a href="https://roadtraffic.dft.gov.uk/downloads" target="_blank">roadtraffic.dft.gov.uk/downloads</a></li>
                    <li><strong>File Name:</strong> <code>data/collisions.csv</code> (preserved unmodified)</li>
                    <li><strong>Actual Record Count:</strong> <strong>{raw_rows:,}</strong></li>
                    <li><strong>Actual Feature Count:</strong> <strong>{raw_cols}</strong> columns</li>
                    <li><strong>Available Year Range:</strong> <strong>{yr_range}</strong></li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ds_col2:
        st.markdown(
            f"""
            <div class="sr-card">
                <div style="font-weight:700; margin-bottom:8px;">Main Feature Categories</div>
                <ul style="margin:0; padding-left:18px; line-height:1.75; color:{COLORS['muted']}; font-size:0.90rem;">
                    <li><strong>Temporal:</strong> Date, day of week, time, collision year.</li>
                    <li><strong>Spatial:</strong> Latitude, longitude, OSGR easting/northing, police force, ONS district, LSOA.</li>
                    <li><strong>Road Layout:</strong> Road class, road type, speed limit, junction detail &amp; control, crossings.</li>
                    <li><strong>Environment:</strong> Weather conditions, ambient lighting, road surface, carriageway hazards.</li>
                    <li><strong>Target &amp; Post-Outcome:</strong> Severity (Fatal/Serious/Slight), vehicles, casualties, enhanced injury fields (excluded from pre-outcome ML).</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # E. ML Algorithms & F. Four Team Members
    st.markdown('<div class="sr-section-title">E. Machine Learning Algorithms</div>', unsafe_allow_html=True)
    ac1, ac2, ac3 = st.columns(3)
    with ac1:
        st.markdown('<div class="sr-card"><strong>📈 Regression</strong><p style="font-size:0.86rem;color:#475569;margin-bottom:0;"><b>Linear Regression</b> captures smooth linear trends and seasonal sinusoids; <b>Random Forest Regressor</b> captures non-linear lag interactions across monthly collision counts.</p></div>', unsafe_allow_html=True)
    with ac2:
        st.markdown('<div class="sr-card"><strong>🎯 Classification</strong><p style="font-size:0.86rem;color:#475569;margin-bottom:0;"><b>Logistic Regression</b> provides interpretable linear probabilities; <b>Decision Tree</b> and <b>Random Forest</b> model non-linear road/weather interactions under balanced class weights.</p></div>', unsafe_allow_html=True)
    with ac3:
        st.markdown('<div class="sr-card"><strong>🧩 Clustering</strong><p style="font-size:0.86rem;color:#475569;margin-bottom:0;"><b>K-Means</b> partitions observations into cohesive profiles evaluated via Silhouette &amp; Davies–Bouldin; <b>DBSCAN</b> serves as a density-based noise comparison.</p></div>', unsafe_allow_html=True)

    st.markdown('<div class="sr-section-title">F. Four Team Members (Editable in <code>src/config.py</code>)</div>', unsafe_allow_html=True)
    tc = st.columns(4)
    for col, mem in zip(tc, TEAM_MEMBERS):
        with col:
            st.markdown(
                f"""
                <div class="sr-card" style="border-top:4px solid {COLORS['royal_blue']}; min-height:190px;">
                    <div style="font-size:0.75rem; font-weight:700; color:{COLORS['royal_blue']}; text-transform:uppercase;">{mem['role_id']}</div>
                    <div style="font-weight:700; color:{COLORS['text']}; margin:3px 0 6px 0;">{mem['name']}</div>
                    <div style="font-size:0.83rem; font-weight:600; color:{COLORS['teal']}; margin-bottom:6px;">{mem['responsibility']}</div>
                    <div style="font-size:0.8rem; color:{COLORS['muted']}; line-height:1.45;">{mem['description']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # G. Technologies Used
    st.markdown('<div class="sr-section-title">G. Technologies Used</div>', unsafe_allow_html=True)
    techs = [
        ("Python 3.12", "Core runtime & pipeline orchestration"),
        ("Pandas", "Vectorised ingestion, cleaning & aggregations"),
        ("NumPy", "Numerical computing & cyclical features"),
        ("Scikit-learn", "Pipelines, ML models & validation metrics"),
        ("Matplotlib", "Static publication-ready EDA figures"),
        ("Seaborn", "Statistical heatmaps & plots"),
        ("Plotly", "Interactive charts & geospatial maps"),
        ("Streamlit", "Responsive multipage analytics web app"),
    ]
    gc = st.columns(4)
    for i, (name, desc) in enumerate(techs):
        with gc[i % 4]:
            st.markdown(
                f'<div class="sr-card" style="padding:12px 14px; text-align:center;">'
                f'<div style="font-weight:700; color:{COLORS["navy"]};">{name}</div>'
                f'<div style="font-size:0.78rem; color:{COLORS["muted"]};">{desc}</div></div>',
                unsafe_allow_html=True,
            )

    # H. Expected Outcomes & I. Limitations / Future Scope
    st.markdown('<div class="sr-section-title">H. Limitations &amp; Future Scope</div>', unsafe_allow_html=True)
    lc1, lc2 = st.columns(2)
    with lc1:
        st.markdown(
            f"""
            <div class="sr-card" style="border-left:4px solid {COLORS['orange']};">
                <h5 style="margin-top:0;">Known Limitations</h5>
                <ul style="margin:0; padding-left:18px; font-size:0.88rem; color:{COLORS['muted']}; line-height:1.65;">
                    <li>Historical records only — not a real-time crash prediction system.</li>
                    <li>Missing and deprecated STATS19 fields (coded <code>-1</code>) vary by reporting year.</li>
                    <li>Severe class imbalance (Fatal ≈ 1.5%) limits minority-class precision.</li>
                    <li>Raw collision counts do not measure true risk without traffic-volume exposure data.</li>
                    <li>Clustering describes historical similarity, not guaranteed future hotspots.</li>
                    <li>Predictions are statistical estimates, not deterministic crash outcomes.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with lc2:
        st.markdown(
            f"""
            <div class="sr-card" style="border-left:4px solid {COLORS['teal']};">
                <h5 style="margin-top:0;">Future Scope</h5>
                <ul style="margin:0; padding-left:18px; font-size:0.88rem; color:{COLORS['muted']}; line-height:1.65;">
                    <li>Integrate UK DfT vehicle-miles travelled (traffic exposure) tables for rate modelling.</li>
                    <li>Link vehicle and casualty STATS19 companion tables for deeper post-hoc safety audits.</li>
                    <li>Add multi-year longitudinal spatial autocorrelation analysis.</li>
                    <li>Evaluate calibrated gradient-boosting models with strict temporal validation.</li>
                    <li>Incorporate OpenStreetMap road geometry enrichment where licensed.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_disclaimer()
