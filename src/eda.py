"""Exploratory Data Analysis report & static chart generator for SafeRoad."""

from __future__ import annotations

import json
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    CLEANED_PARQUET_PATH,
    DAY_ORDER,
    GRAPHS_DIR,
    MONTH_ORDER,
    REPORTS_DIR,
    SEVERITY_COLORS,
    ensure_directories,
)


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute real EDA summary statistics from the cleaned dataset."""
    total = int(len(df))
    by_year = {
        str(k): int(v)
        for k, v in df["collision_year"].value_counts().sort_index().items()
    }
    by_month = {
        m: int((df["month_name"].astype(str) == m).sum()) for m in MONTH_ORDER
    }
    by_day = {
        d: int((df["day_name"].astype(str) == d).sum()) for d in DAY_ORDER
    }
    by_severity = {
        str(k): int(v)
        for k, v in df["severity_label"].value_counts().items()
    }
    by_road_type = {
        str(k): int(v)
        for k, v in df["road_type_label"].value_counts().items()
    }
    by_speed = {
        str(k): int(v)
        for k, v in df["speed_limit_label"].value_counts().items()
    }
    by_weather = {
        str(k): int(v)
        for k, v in df["weather_label"].value_counts().items()
    }
    by_light = {
        str(k): int(v)
        for k, v in df["light_label"].value_counts().items()
    }
    by_surface = {
        str(k): int(v)
        for k, v in df["road_surface_label"].value_counts().items()
    }
    top_regions = {
        str(k): int(v)
        for k, v in df["region_label"].value_counts().head(15).items()
    }

    corr_cols = [
        c for c in ["collision_severity", "number_of_vehicles", "number_of_casualties", "speed_limit_clean", "hour", "day_of_week"]
        if c in df.columns
    ]
    corr_matrix = df[corr_cols].corr(numeric_only=True).round(3).fillna(0).to_dict()

    return {
        "total_records": total,
        "total_casualties": int(df["number_of_casualties"].sum()) if "number_of_casualties" in df.columns else 0,
        "total_vehicles": int(df["number_of_vehicles"].sum()) if "number_of_vehicles" in df.columns else 0,
        "mean_casualties": round(float(df["number_of_casualties"].mean()), 3) if "number_of_casualties" in df.columns else 0.0,
        "mean_vehicles": round(float(df["number_of_vehicles"].mean()), 3) if "number_of_vehicles" in df.columns else 0.0,
        "by_year": by_year,
        "by_month": by_month,
        "by_day": by_day,
        "by_severity": by_severity,
        "by_road_type": by_road_type,
        "by_speed_limit": by_speed,
        "by_weather": by_weather,
        "by_lighting": by_light,
        "by_road_surface": by_surface,
        "top_regions": top_regions,
        "valid_coords_count": int(df["valid_coords"].sum()) if "valid_coords" in df.columns else 0,
        "correlation_matrix": corr_matrix,
        "exposure_note": (
            "Raw collision counts are NOT exposure-adjusted accident risk. "
            "Traffic-volume data (vehicle-miles travelled) would be required for true rate comparisons."
        ),
    }


def save_static_eda_charts(df: pd.DataFrame) -> list[str]:
    """Generate publication-quality Matplotlib/Seaborn charts in outputs/graphs/."""
    ensure_directories()
    sns.set_theme(style="whitegrid", font_scale=0.95)
    saved: list[str] = []

    # 1. Yearly trend & severity
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    yr_counts = df["collision_year"].value_counts().sort_index()
    bars = axes[0].bar(yr_counts.index.astype(str), yr_counts.values, color="#2563EB", edgecolor="white")
    axes[0].set_title("Annual Recorded Collisions (UK STATS19)", fontweight="bold")
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Collision Count")
    for b in bars:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height(), f"{int(b.get_height()):,}",
                     ha="center", va="bottom", fontsize=8)

    sev_counts = df["severity_label"].value_counts()
    colors = [SEVERITY_COLORS.get(str(k), "#64748B") for k in sev_counts.index]
    axes[1].pie(
        sev_counts.values, labels=sev_counts.index, autopct="%1.1f%%",
        colors=colors, startangle=90, wedgeprops={"width": 0.48, "edgecolor": "white"}
    )
    axes[1].set_title("Collision Severity Distribution", fontweight="bold")
    fig.tight_layout()
    p1 = GRAPHS_DIR / "eda_yearly_and_severity.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Hour of day & Day of week
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    hr_counts = df["hour"].dropna().astype(int).value_counts().sort_index()
    axes[0].fill_between(hr_counts.index, hr_counts.values, color="#14B8A6", alpha=0.25)
    axes[0].plot(hr_counts.index, hr_counts.values, color="#14B8A6", marker="o", linewidth=2)
    axes[0].set_title("Collisions by Hour of Day", fontweight="bold")
    axes[0].set_xlabel("Hour (0–23)")
    axes[0].set_ylabel("Collision Count")
    axes[0].set_xticks(range(0, 24, 2))

    day_counts = df["day_name"].astype(str).value_counts().reindex(DAY_ORDER).fillna(0)
    axes[1].bar(day_counts.index, day_counts.values, color="#14243A")
    axes[1].set_title("Collisions by Day of Week", fontweight="bold")
    axes[1].set_xlabel("Day")
    axes[1].set_ylabel("Collision Count")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    p2 = GRAPHS_DIR / "eda_temporal_patterns.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Year-Month Heatmap
    ym = df.groupby(["collision_year", "month"]).size().unstack(fill_value=0)
    ym.columns = [MONTH_ORDER[int(c) - 1] for c in ym.columns]
    fig, ax = plt.subplots(figsize=(12, 4.4))
    sns.heatmap(ym, annot=True, fmt=",", cmap="YlGnBu", ax=ax, linewidths=0.5)
    ax.set_title("Year–Month Collision Count Heatmap", fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Year")
    fig.tight_layout()
    p3 = GRAPHS_DIR / "eda_year_month_heatmap.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    # 4. Correlation Heatmap
    corr_cols = [
        c for c in ["collision_severity", "number_of_vehicles", "number_of_casualties", "speed_limit_clean", "hour", "day_of_week"]
        if c in df.columns
    ]
    corr = df[corr_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(7.5, 5.8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax, linewidths=0.5)
    ax.set_title("Correlation Matrix (Numerical Variables)", fontweight="bold")
    fig.tight_layout()
    p4 = GRAPHS_DIR / "eda_correlation_heatmap.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(str(p4))

    return saved


def run_eda_pipeline() -> dict[str, Any]:
    ensure_directories()
    df = pd.read_parquet(CLEANED_PARQUET_PATH)
    summary = compute_eda_summary(df)
    summary["saved_charts"] = save_static_eda_charts(df)
    with open(REPORTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    res = run_eda_pipeline()
    print(f"EDA completed. Total records: {res['total_records']:,} | Charts saved: {len(res['saved_charts'])}")
