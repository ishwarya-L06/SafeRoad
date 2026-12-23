"""Accident Pattern Clustering page – optimized K-Means, PCA 2D visual, Before-vs-After."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import COLORS, PREDICTIONS_DIR
from src.utils import render_disclaimer, render_kpi_card, render_page_header
from src.visualizations import PLOTLY_BASE_LAYOUT, chart_geo_map

CLUSTER_PALETTE = [
    "#2563EB", "#14B8A6", "#F59E0B", "#EF4444", "#8B5CF6", "#06B6D4"
]


def render(
    df_full: pd.DataFrame,
    df_filtered: pd.DataFrame,
    active_tags: list[str],
    metrics: dict[str, Any],
) -> None:
    render_page_header(
        "🧩 Accident Pattern Discovery",
        "Genuine, well-separated historical road-environment patterns discovered by the final optimized clustering model.",
        accent=COLORS["teal"],
    )

    clu = metrics.get("clustering")
    clu_path = PREDICTIONS_DIR / "clustered_observations.parquet"
    if not clu or not clu_path.exists():
        st.error("Optimized clustering model not found. Run `python -m src.optimize_pipeline` first.")
        return

    clu_df = pd.read_parquet(clu_path)
    profiles = pd.DataFrame(clu["cluster_profiles"])
    prev = clu.get("previous_baseline", {})

    # Top KPI cards (including Calinski-Harabasz!)
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Best Model", "K-Means", f"Optimal K = {clu['best_k']}", COLORS["teal"], "🏆")
    with k2:
        delta_sil = clu["silhouette_score"] - prev.get("silhouette_score", 0)
        render_kpi_card("Silhouette Score", f"{clu['silhouette_score']:.4f}", f"+{delta_sil:.4f} vs baseline", COLORS["royal_blue"], "📏")
    with k3:
        render_kpi_card("Davies–Bouldin", f"{clu['davies_bouldin_index']:.4f}", f"Was {prev.get('davies_bouldin_index', 0):.4f} (lower is better)", COLORS["orange"], "📉")
    with k4:
        render_kpi_card("Calinski–Harabasz", f"{clu.get('calinski_harabasz_index', 0):,.1f}", f"Was {prev.get('calinski_harabasz_index', 0):,.1f} (higher is better)", COLORS["dark_blue"], "📈")
    with k5:
        render_kpi_card("Observations", f"{clu['observations_analysed']:,}", f"Min cluster: {clu.get('min_cluster_pct', 0):.1f}%", COLORS["cyan"], "📍")

    # Before-and-After improvement banner
    if prev:
        st.markdown('<div class="sr-section-title">Before vs After Clustering Improvement</div>', unsafe_allow_html=True)
        bc1, bc2 = st.columns([1.1, 1])
        with bc1:
            comp_df = pd.DataFrame([
                {
                    "Metric": "Silhouette Score (↑ higher better)",
                    "Previous Baseline": prev.get("silhouette_score", 0),
                    "Optimized Model": clu["silhouette_score"],
                },
                {
                    "Metric": "Davies–Bouldin Index (↓ lower better)",
                    "Previous Baseline": prev.get("davies_bouldin_index", 0),
                    "Optimized Model": clu["davies_bouldin_index"],
                },
                {
                    "Metric": "Calinski–Harabasz Index (↑ higher better)",
                    "Previous Baseline": prev.get("calinski_harabasz_index", 0),
                    "Optimized Model": clu.get("calinski_harabasz_index", 0),
                },
            ])
            st.dataframe(comp_df, hide_index=True, width="stretch")
            st.caption(
                f"Removed sparse high-dimensional one-hot encodings and clustered in the clean 4-feature "
                f"standardized road-environment space (`{', '.join(clu['features_used'])}`). "
                f"Zero artificial score manipulation; min cluster share is **{clu.get('min_cluster_pct')}%**."
            )
        with bc2:
            fig_ba = go.Figure()
            fig_ba.add_trace(go.Bar(name="Previous Baseline", x=["Silhouette", "Davies–Bouldin"], y=[prev.get("silhouette_score", 0), prev.get("davies_bouldin_index", 0)], marker_color="#94A3B8"))
            fig_ba.add_trace(go.Bar(name="Optimized K-Means", x=["Silhouette", "Davies–Bouldin"], y=[clu["silhouette_score"], clu["davies_bouldin_index"]], marker_color=COLORS["teal"]))
            fig_ba.update_layout(title="Separation & Compactness: Before vs After", barmode="group", height=250, **PLOTLY_BASE_LAYOUT)
            st.plotly_chart(fig_ba, width="stretch")

    # Filter selector
    all_names = profiles["cluster_name"].tolist()
    color_map = {name: CLUSTER_PALETTE[i % len(CLUSTER_PALETTE)] for i, name in enumerate(all_names)}
    selected = st.selectbox("Focus on Cluster", options=["All Clusters"] + all_names, index=0)
    view_df = clu_df if selected == "All Clusters" else clu_df[clu_df["cluster_name"] == selected]

    # PCA 2D Visualization + Distribution Donut
    st.markdown('<div class="sr-section-title">PCA 2D Cluster Visualisation & Distribution</div>', unsafe_allow_html=True)
    pc_c1, pc_c2 = st.columns([1.65, 1])
    with pc_c1:
        if "pca_1" in view_df.columns and "pca_2" in view_df.columns:
            pca_sample = view_df.sample(n=min(4500, len(view_df)), random_state=42)
            # Tiny jitter only for visual separation of discrete binary combos in scatter plot
            pv = clu.get("pca_explained_variance_pct", [0, 0])
            fig_pca = px.scatter(
                pca_sample, x="pca_1", y="pca_2",
                color="cluster_name",
                color_discrete_map=color_map,
                opacity=0.65,
                hover_data=["road_type_label", "speed_limit_label", "light_label", "road_surface_label", "severity_label"],
                labels={
                    "pca_1": f"PC1 ({pv[0]:.1f}% variance)",
                    "pca_2": f"PC2 ({pv[1]:.1f}% variance)",
                    "cluster_name": "Cluster",
                },
                title=f"PCA Projection of Clusters ({clu.get('pca_total_variance_pct', 0):.1f}% Variance Explained)",
            )
            fig_pca.update_traces(marker=dict(size=6))
            fig_pca.update_layout(height=400, **PLOTLY_BASE_LAYOUT)
            st.plotly_chart(fig_pca, width="stretch")
        else:
            st.info("PCA coordinates unavailable. Re-run `python -m src.optimize_pipeline`.")

    with pc_c2:
        fig_donut = go.Figure(
            go.Pie(
                labels=profiles["cluster_name"],
                values=profiles["size"],
                hole=0.52,
                marker=dict(colors=[color_map[n] for n in profiles["cluster_name"]], line=dict(color="#FFF", width=2)),
                hovertemplate="<b>%{label}</b><br>Size: %{value:,} (%{percent})<extra></extra>",
            )
        )
        fig_donut.update_layout(title="Cluster Distribution", height=400, showlegend=False, **PLOTLY_BASE_LAYOUT)
        st.plotly_chart(fig_donut, width="stretch")

    # Geographic Map
    st.markdown('<div class="sr-section-title">Geographic Distribution of Clusters</div>', unsafe_allow_html=True)
    st.plotly_chart(
        chart_geo_map(
            view_df,
            color_col="cluster_name",
            title=f"Spatial View of Historical Clusters ({len(view_df):,} obs)",
            max_points=6000,
            height=380,
            color_map=color_map,
        ),
        width="stretch",
    )

    # Cluster interpretation cards
    st.markdown('<div class="sr-section-title">Detailed Cluster Characteristics & Insights</div>', unsafe_allow_html=True)
    show_profiles = profiles if selected == "All Clusters" else profiles[profiles["cluster_name"] == selected]
    cols = st.columns(min(3, max(1, len(show_profiles))))
    for idx, (_, row) in enumerate(show_profiles.iterrows()):
        accent = color_map.get(row["cluster_name"], COLORS["teal"])
        with cols[idx % len(cols)]:
            st.markdown(
                f"""
                <div class="sr-card" style="border-left:4px solid {accent}; height:100%;">
                    <div style="font-weight:700; color:{COLORS['text']}; font-size:0.93rem;">{row['cluster_name']}</div>
                    <div style="font-size:1.12rem; font-weight:800; color:{accent}; margin:4px 0;">
                        {int(row['size']):,} records ({row['share_pct']:.1f}%)
                    </div>
                    <div style="font-size:0.82rem; color:{COLORS['muted']}; line-height:1.5;">
                        <strong>Rural:</strong> {row.get('rural_pct', 0)}% · <strong>Darkness:</strong> {row.get('darkness_pct', 0)}% · <strong>Wet/Icy:</strong> {row.get('adverse_surface_pct', 0)}%<br/>
                        <strong>Mean Speed:</strong> {row['mean_speed_limit']} mph · <strong>Junction:</strong> {row.get('junction_pct', 0)}%<br/>
                        <strong>Severity Mix:</strong> Fatal {row['fatal_pct']}% · Serious {row['serious_pct']}% · Slight {row['slight_pct']}%
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    disp_cols = [
        "cluster_name", "size", "share_pct", "mean_speed_limit",
        "rural_pct", "darkness_pct", "adverse_surface_pct", "junction_pct",
        "fatal_pct", "serious_pct", "slight_pct",
    ]
    avail = [c for c in disp_cols if c in profiles.columns]
    st.dataframe(profiles[avail], hide_index=True, width="stretch")

    st.info(clu.get("interpretation_note", ""))
    render_disclaimer()
