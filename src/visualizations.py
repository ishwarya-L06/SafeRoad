"""Reusable Plotly visualisation builders for SafeRoad."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import COLORS, DAY_ORDER, MONTH_ORDER, SEVERITY_COLORS

PLOTLY_BASE_LAYOUT = dict(
    font=dict(family="Inter, Segoe UI, sans-serif", color=COLORS["text"], size=12),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#FFFFFF",
    margin=dict(l=40, r=20, t=48, b=40),
    hoverlabel=dict(bgcolor=COLORS["navy"], font_color="#FFFFFF", font_size=12),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)


def _apply_style(fig: go.Figure, title: str, height: int = 340) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=COLORS["text"]), x=0.01),
        height=height,
        **PLOTLY_BASE_LAYOUT,
    )
    fig.update_xaxes(showgrid=False, linecolor=COLORS["border"])
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor=COLORS["border"])
    return fig


def chart_monthly_trend(df: pd.DataFrame, height: int = 350) -> go.Figure:
    if df.empty or "parsed_date" not in df.columns:
        return go.Figure()
    m = (
        df.assign(ym=df["parsed_date"].dt.to_period("M").dt.to_timestamp())
        .groupby("ym", observed=True)
        .size()
        .reset_index(name="count")
        .sort_values("ym")
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=m["ym"], y=m["count"],
            mode="lines+markers",
            name="Monthly Collisions",
            line=dict(color=COLORS["royal_blue"], width=2.5),
            marker=dict(size=5, color=COLORS["royal_blue"]),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.10)",
            hovertemplate="<b>%{x|%b %Y}</b><br>Collisions: %{y:,}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Month")
    fig.update_yaxes(title="Collision Count")
    return _apply_style(fig, "Monthly Collision Trend (Historical Records)", height=height)


def chart_severity_donut(df: pd.DataFrame, height: int = 350) -> go.Figure:
    if df.empty or "severity_label" not in df.columns:
        return go.Figure()
    order = ["Fatal", "Serious", "Slight"]
    vc = df["severity_label"].astype(str).value_counts().reindex(order).dropna().reset_index()
    vc.columns = ["severity", "count"]
    fig = go.Figure(
        go.Pie(
            labels=vc["severity"],
            values=vc["count"],
            hole=0.58,
            marker=dict(colors=[SEVERITY_COLORS.get(s, COLORS["slate"]) for s in vc["severity"]],
                        line=dict(color="#FFFFFF", width=2)),
            textinfo="label+percent",
            hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
        )
    )
    fig.add_annotation(
        text=f"<b>{len(df):,}</b><br><span style='font-size:11px;color:#64748B'>Records</span>",
        x=0.5, y=0.5, showarrow=False, font=dict(size=16, color=COLORS["text"]),
    )
    return _apply_style(fig, "Collision Severity Distribution", height=height)


def chart_yearly_bars(df: pd.DataFrame, height: int = 340) -> go.Figure:
    if df.empty or "collision_year" not in df.columns:
        return go.Figure()
    g = (
        df.groupby(["collision_year", "severity_label"], observed=True)
        .size()
        .reset_index(name="count")
    )
    fig = px.bar(
        g, x="collision_year", y="count", color="severity_label",
        category_orders={"severity_label": ["Slight", "Serious", "Fatal"]},
        color_discrete_map=SEVERITY_COLORS,
        barmode="stack",
        labels={"collision_year": "Year", "count": "Collisions", "severity_label": "Severity"},
    )
    fig.update_xaxes(type="category")
    return _apply_style(fig, "Annual Collisions by Severity", height=height)


def chart_day_of_week(df: pd.DataFrame, height: int = 330) -> go.Figure:
    if df.empty or "day_name" not in df.columns:
        return go.Figure()
    vc = df["day_name"].astype(str).value_counts().reindex(DAY_ORDER).fillna(0).reset_index()
    vc.columns = ["day", "count"]
    peak = vc["count"].max()
    bar_colors = [COLORS["royal_blue"] if v == peak else COLORS["teal"] for v in vc["count"]]
    fig = go.Figure(
        go.Bar(
            x=vc["day"], y=vc["count"],
            marker_color=bar_colors,
            hovertemplate="<b>%{x}</b><br>Collisions: %{y:,}<extra></extra>",
        )
    )
    fig.update_xaxes(title="")
    fig.update_yaxes(title="Collisions")
    return _apply_style(fig, "Collisions by Day of Week", height=height)


def chart_road_type(df: pd.DataFrame, height: int = 330) -> go.Figure:
    if df.empty or "road_type_label" not in df.columns:
        return go.Figure()
    vc = df["road_type_label"].astype(str).value_counts().sort_values(ascending=True).reset_index()
    vc.columns = ["road_type", "count"]
    fig = go.Figure(
        go.Bar(
            x=vc["count"], y=vc["road_type"],
            orientation="h",
            marker_color=COLORS["dark_blue"],
            hovertemplate="<b>%{y}</b><br>Collisions: %{x:,}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Collisions")
    fig.update_yaxes(title="")
    return _apply_style(fig, "Collisions by Road Type", height=height)


def chart_speed_limit(df: pd.DataFrame, height: int = 330) -> go.Figure:
    if df.empty or "speed_limit_label" not in df.columns:
        return go.Figure()
    vc = df["speed_limit_label"].astype(str).value_counts().reset_index()
    vc.columns = ["speed_limit", "count"]
    order_key = lambda s: int(s.split()[0]) if s.split()[0].isdigit() else 999
    vc["sort_k"] = vc["speed_limit"].map(order_key)
    vc = vc.sort_values("sort_k")
    fig = go.Figure(
        go.Bar(
            x=vc["speed_limit"], y=vc["count"],
            marker_color=COLORS["cyan"],
            hovertemplate="<b>%{x}</b><br>Collisions: %{y:,}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Posted Speed Limit")
    fig.update_yaxes(title="Collisions")
    return _apply_style(fig, "Collisions by Speed Limit", height=height)


def chart_hour_of_day(df: pd.DataFrame, height: int = 330) -> go.Figure:
    if df.empty or "hour" not in df.columns:
        return go.Figure()
    vc = df["hour"].dropna().astype(int).value_counts().sort_index().reset_index()
    vc.columns = ["hour", "count"]
    fig = go.Figure(
        go.Scatter(
            x=vc["hour"], y=vc["count"],
            mode="lines+markers",
            line=dict(color=COLORS["teal"], width=2.5),
            fill="tozeroy",
            fillcolor="rgba(20, 184, 166, 0.14)",
            hovertemplate="<b>%{x:02d}:00</b><br>Collisions: %{y:,}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Hour of Day (0–23)", dtick=2)
    fig.update_yaxes(title="Collisions")
    return _apply_style(fig, "Collisions by Hour of Day", height=height)


def chart_year_month_heatmap(df: pd.DataFrame, height: int = 340) -> go.Figure:
    if df.empty or "month" not in df.columns:
        return go.Figure()
    piv = df.groupby(["collision_year", "month"], observed=True).size().unstack(fill_value=0)
    piv = piv.reindex(columns=list(range(1, 13)), fill_value=0)
    piv.columns = MONTH_ORDER
    fig = go.Figure(
        go.Heatmap(
            z=piv.values,
            x=piv.columns.tolist(),
            y=[str(y) for y in piv.index.tolist()],
            colorscale=[[0, "#EFF6FF"], [0.5, "#38BDF8"], [1, "#0B1220"]],
            text=piv.values,
            texttemplate="%{text:,}",
            hovertemplate="<b>%{y} – %{x}</b><br>Collisions: %{z:,}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _apply_style(fig, "Year–Month Collision Heatmap", height=height)


def chart_condition_bar(df: pd.DataFrame, col: str, title: str, color: str = COLORS["royal_blue"], height: int = 340, top_n: int = 10) -> go.Figure:
    if df.empty or col not in df.columns:
        return go.Figure()
    vc = df[col].astype(str).value_counts().head(top_n).sort_values(ascending=True).reset_index()
    vc.columns = ["category", "count"]
    fig = go.Figure(
        go.Bar(
            x=vc["count"], y=vc["category"],
            orientation="h",
            marker_color=color,
            hovertemplate="<b>%{y}</b><br>Collisions: %{x:,}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Collisions")
    fig.update_yaxes(title="")
    return _apply_style(fig, title, height=height)


def chart_condition_severity_pct(df: pd.DataFrame, col: str, title: str, height: int = 340, top_n: int = 7) -> go.Figure:
    if df.empty or col not in df.columns or "severity_label" not in df.columns:
        return go.Figure()
    top_cats = df[col].astype(str).value_counts().head(top_n).index.tolist()
    sub = df[df[col].astype(str).isin(top_cats)]
    ct = pd.crosstab(sub[col].astype(str), sub["severity_label"].astype(str), normalize="index") * 100
    for sev in ["Slight", "Serious", "Fatal"]:
        if sev not in ct.columns:
            ct[sev] = 0.0
    ct = ct[["Slight", "Serious", "Fatal"]].reset_index()
    fig = go.Figure()
    for sev in ["Slight", "Serious", "Fatal"]:
        fig.add_trace(
            go.Bar(
                name=sev,
                x=ct[col],
                y=ct[sev],
                marker_color=SEVERITY_COLORS[sev],
                hovertemplate=f"<b>%{{x}}</b><br>{sev}: %{{y:.2f}}%<extra></extra>",
            )
        )
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="Share (%)", range=[0, 100])
    fig.update_xaxes(tickangle=-15)
    return _apply_style(fig, title, height=height)


def chart_correlation_heatmap(df: pd.DataFrame, height: int = 380) -> go.Figure:
    cols = [
        c for c in ["collision_severity", "number_of_vehicles", "number_of_casualties", "speed_limit_clean", "hour", "day_of_week"]
        if c in df.columns
    ]
    if df.empty or len(cols) < 2:
        return go.Figure()
    corr = df[cols].corr(numeric_only=True).round(2)
    labels = [c.replace("_clean", "").replace("_", " ").title() for c in corr.columns]
    fig = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=labels,
            y=labels,
            zmin=-1, zmax=1,
            colorscale="RdBu_r",
            text=corr.values,
            texttemplate="%{text:.2f}",
            hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>",
        )
    )
    return _apply_style(fig, "Numerical Variable Correlation Matrix", height=height)


def chart_geo_map(
    df: pd.DataFrame,
    color_col: str = "severity_label",
    title: str = "Historical Collision Locations (Sampled)",
    max_points: int = 6000,
    height: int = 420,
    color_map: dict[str, str] | None = None,
) -> go.Figure:
    """Fast token-free interactive OpenStreetMap / Carto scatter map."""
    if df.empty or "latitude" not in df.columns or "longitude" not in df.columns:
        return go.Figure()
    valid = df.dropna(subset=["latitude", "longitude"])
    if "valid_coords" in valid.columns:
        valid = valid[valid["valid_coords"]]
    if valid.empty:
        return go.Figure()
    sample = valid.sample(n=min(max_points, len(valid)), random_state=42) if len(valid) > max_points else valid
    cmap = color_map or (SEVERITY_COLORS if color_col == "severity_label" else None)

    hover_cols = [c for c in ["collision_year", "region_label", "road_type_label", "speed_limit_label"] if c in sample.columns]

    # Plotly 6+/7+ uses scatter_map; fall back cleanly on older versions
    map_fn = getattr(px, "scatter_map", None)
    if map_fn is None:
        map_fn = px.scatter_mapbox
    kw = dict(
        lat="latitude",
        lon="longitude",
        color=color_col if color_col in sample.columns else None,
        color_discrete_map=cmap,
        hover_data=hover_cols,
        zoom=4.8,
        center=dict(lat=53.5, lon=-1.8),
        opacity=0.65,
        height=height,
    )
    if map_fn.__name__ == "scatter_map":
        kw["map_style"] = "carto-positron"
    else:
        kw["mapbox_style"] = "carto-positron"

    fig = map_fn(sample, **kw)
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=COLORS["text"]), x=0.01),
        margin=dict(l=0, r=0, t=42, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig


def chart_confusion_matrix(cm: list[list[int]], labels: list[str], title: str = "Confusion Matrix", height: int = 360) -> go.Figure:
    arr = np.array(cm)
    fig = go.Figure(
        go.Heatmap(
            z=arr,
            x=[f"Pred: {l}" for l in labels],
            y=[f"True: {l}" for l in labels],
            colorscale=[[0, "#F8FAFC"], [0.5, "#93C5FD"], [1, "#1D4ED8"]],
            text=arr,
            texttemplate="%{text:,}",
            hovertemplate="%{y}<br>%{x}<br>Count: %{z:,}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _apply_style(fig, title, height=height)
