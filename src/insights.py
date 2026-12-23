"""Deterministic Dynamic Insights Engine for SafeRoad.

All insights are computed live from actual filtered Pandas data or genuine
saved ML evaluation metrics. Zero hardcoded figures, zero external LLM calls.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import COLORS


def _safe_pct(num: float, den: float) -> float:
    return (num / den * 100.0) if den and den > 0 else 0.0


def generate_temporal_insights(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Generate temporal insights (peak year, month, day of week, year-over-year change)."""
    if df.empty:
        return []
    insights: list[dict[str, Any]] = []
    n = len(df)

    # Peak year
    if "collision_year" in df.columns:
        yr = df["collision_year"].value_counts().sort_index()
        if len(yr) >= 1:
            peak_yr = int(yr.idxmax())
            peak_yr_cnt = int(yr.max())
            pct = _safe_pct(peak_yr_cnt, n)
            desc = (
                f"{peak_yr} recorded the highest number of collision observations in the "
                f"selected period, with {peak_yr_cnt:,} records ({pct:.1f}% of the filtered dataset)."
            )
            if len(yr) >= 2:
                first_yr, last_yr = int(yr.index[0]), int(yr.index[-1])
                first_val, last_val = int(yr.iloc[0]), int(yr.iloc[-1])
                chg = _safe_pct(last_val - first_val, first_val)
                direction = "higher" if chg >= 0 else "lower"
                desc += (
                    f" Counts in {last_yr} ({last_val:,}) are {abs(chg):.1f}% {direction} "
                    f"than {first_yr} ({first_val:,}); note these are unadjusted for traffic volume."
                )
            insights.append({
                "title": "Peak Accident Year",
                "metric": f"{peak_yr} ({peak_yr_cnt:,})",
                "description": desc,
                "category": "temporal",
                "icon": "📅",
                "accent": COLORS["royal_blue"],
            })

    # Peak day of week
    if "day_name" in df.columns:
        day_vc = df["day_name"].astype(str).value_counts()
        if not day_vc.empty:
            top_day = str(day_vc.index[0])
            top_day_cnt = int(day_vc.iloc[0])
            insights.append({
                "title": "Peak Day of Week",
                "metric": f"{top_day} ({_safe_pct(top_day_cnt, n):.1f}%)",
                "description": (
                    f"{top_day} recorded the highest number of collision records in the selected "
                    f"period, with {top_day_cnt:,} observations out of {n:,}."
                ),
                "category": "temporal",
                "icon": "📆",
                "accent": COLORS["teal"],
            })

    # Peak month
    if "month_name" in df.columns:
        m_vc = df["month_name"].astype(str).value_counts()
        if not m_vc.empty:
            top_m = str(m_vc.index[0])
            top_m_cnt = int(m_vc.iloc[0])
            insights.append({
                "title": "Peak Calendar Month",
                "metric": f"{top_m} ({top_m_cnt:,})",
                "description": (
                    f"{top_m} accounts for the largest monthly share of observed collisions "
                    f"({_safe_pct(top_m_cnt, n):.1f}% of selected records)."
                ),
                "category": "temporal",
                "icon": "🗓️",
                "accent": COLORS["cyan"],
            })

    # Peak hour
    if "hour" in df.columns and df["hour"].notna().any():
        h_vc = df["hour"].dropna().astype(int).value_counts()
        if not h_vc.empty:
            top_h = int(h_vc.index[0])
            top_h_cnt = int(h_vc.iloc[0])
            insights.append({
                "title": "Peak Collision Hour",
                "metric": f"{top_h:02d}:00–{top_h:02d}:59",
                "description": (
                    f"The busiest recorded hour is {top_h:02d}:00–{top_h:02d}:59 with "
                    f"{top_h_cnt:,} observations ({_safe_pct(top_h_cnt, n):.1f}%)."
                ),
                "category": "temporal",
                "icon": "⏰",
                "accent": COLORS["dark_blue"],
            })

    return insights


def generate_severity_insights(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Generate insights on severity composition and year-on-year severity share."""
    if df.empty or "severity_label" not in df.columns:
        return []
    insights: list[dict[str, Any]] = []
    n = len(df)
    vc = df["severity_label"].astype(str).value_counts()
    if vc.empty:
        return []

    top_sev = str(vc.index[0])
    top_cnt = int(vc.iloc[0])
    slight_cnt = int(vc.get("Slight", 0))
    serious_cnt = int(vc.get("Serious", 0))
    fatal_cnt = int(vc.get("Fatal", 0))

    insights.append({
        "title": "Severity Distribution",
        "metric": f"{top_sev}: {_safe_pct(top_cnt, n):.1f}%",
        "description": (
            f"Of {n:,} selected collisions, Slight accounts for {_safe_pct(slight_cnt, n):.1f}% "
            f"({slight_cnt:,}), Serious for {_safe_pct(serious_cnt, n):.1f}% ({serious_cnt:,}), "
            f"and Fatal for {_safe_pct(fatal_cnt, n):.2f}% ({fatal_cnt:,})."
        ),
        "category": "severity",
        "icon": "🚦",
        "accent": COLORS["orange"],
    })

    if fatal_cnt > 0 and "collision_year" in df.columns and df["collision_year"].nunique() >= 2:
        yr_tot = df.groupby("collision_year").size()
        yr_fat = df[df["severity_label"].astype(str) == "Fatal"].groupby("collision_year").size()
        shares = (yr_fat / yr_tot * 100).dropna()
        if not shares.empty:
            hi_yr = int(shares.idxmax())
            insights.append({
                "title": "Fatal Share Across Years",
                "metric": f"{shares.max():.2f}% in {hi_yr}",
                "description": (
                    f"Among the selected years, {hi_yr} showed the highest observed Fatal share "
                    f"({shares.max():.2f}% of that year's recorded collisions)."
                ),
                "category": "severity",
                "icon": "⚠️",
                "accent": COLORS["red"],
            })

    if "number_of_casualties" in df.columns:
        tot_cas = int(df["number_of_casualties"].sum())
        avg_cas = float(df["number_of_casualties"].mean())
        insights.append({
            "title": "Casualty Burden",
            "metric": f"{tot_cas:,} casualties",
            "description": (
                f"Selected collisions recorded {tot_cas:,} total casualties "
                f"(mean {avg_cas:.2f} casualties per recorded collision)."
            ),
            "category": "severity",
            "icon": "🩺",
            "accent": COLORS["red"],
        })

    return insights


def generate_road_insights(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Generate road layout, speed limit, and junction insights."""
    if df.empty:
        return []
    insights: list[dict[str, Any]] = []
    n = len(df)

    if "road_type_label" in df.columns:
        rt = df["road_type_label"].astype(str).value_counts()
        if not rt.empty:
            top_rt = str(rt.index[0])
            top_cnt = int(rt.iloc[0])
            insights.append({
                "title": "Dominant Road Type",
                "metric": f"{_safe_pct(top_cnt, n):.1f}%",
                "description": (
                    f"{top_rt} represents the largest share of recorded collisions "
                    f"({top_cnt:,} of {n:,} observations). Exposure (traffic volume) is not controlled."
                ),
                "category": "road",
                "icon": "🛣️",
                "accent": COLORS["teal"],
            })

    if "speed_limit_label" in df.columns:
        sl = df["speed_limit_label"].astype(str).value_counts()
        if not sl.empty:
            top_sl = str(sl.index[0])
            top_cnt = int(sl.iloc[0])
            desc = (
                f"Roads posted at {top_sl} account for {top_cnt:,} records "
                f"({_safe_pct(top_cnt, n):.1f}%)."
            )
            if "severity_label" in df.columns:
                hi_spd = df[df["speed_limit_clean"] >= 60] if "speed_limit_clean" in df.columns else df.iloc[0:0]
                if len(hi_spd) >= 20:
                    fat_hi = _safe_pct((hi_spd["severity_label"].astype(str) == "Fatal").sum(), len(hi_spd))
                    fat_all = _safe_pct((df["severity_label"].astype(str) == "Fatal").sum(), n)
                    desc += (
                        f" Observed Fatal share on 60–70 mph roads is {fat_hi:.2f}% "
                        f"versus {fat_all:.2f}% overall (association, not causation)."
                    )
            insights.append({
                "title": "Speed Limit Profile",
                "metric": f"{top_sl} ({top_cnt:,})",
                "description": desc,
                "category": "road",
                "icon": "🏎️",
                "accent": COLORS["royal_blue"],
            })

    if "junction_detail_label" in df.columns:
        jc = df["junction_detail_label"].astype(str)
        not_junc = int((jc == "Not at junction").sum())
        at_junc = n - not_junc
        insights.append({
            "title": "Junction Involvement",
            "metric": f"{_safe_pct(at_junc, n):.1f}% at/near junction",
            "description": (
                f"{at_junc:,} observations occurred at or within 20m of a junction (including unknown codes), "
                f"compared with {not_junc:,} ({_safe_pct(not_junc, n):.1f}%) classified as not at a junction."
            ),
            "category": "road",
            "icon": "🔀",
            "accent": COLORS["orange"],
        })

    return insights


def generate_weather_insights(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Generate weather condition insights."""
    if df.empty or "weather_label" not in df.columns:
        return []
    n = len(df)
    vc = df["weather_label"].astype(str).value_counts()
    if vc.empty:
        return []
    top_w = str(vc.index[0])
    top_cnt = int(vc.iloc[0])
    rain_mask = df["weather_label"].astype(str).str.contains("Rain", case=False, na=False)
    rain_cnt = int(rain_mask.sum())
    return [{
        "title": "Weather Conditions",
        "metric": f"{_safe_pct(top_cnt, n):.1f}% {top_w.split()[0]}",
        "description": (
            f"{top_w} accounts for {top_cnt:,} records ({_safe_pct(top_cnt, n):.1f}%), "
            f"while rain-related conditions represent {rain_cnt:,} records ({_safe_pct(rain_cnt, n):.1f}%). "
            f"Weather prevalence reflects total driving hours as well as road conditions."
        ),
        "category": "weather",
        "icon": "🌦️",
        "accent": COLORS["cyan"],
    }]


def generate_lighting_insights(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Generate ambient lighting condition insights."""
    if df.empty or "light_label" not in df.columns:
        return []
    n = len(df)
    vc = df["light_label"].astype(str).value_counts()
    if vc.empty:
        return []
    day_cnt = int(vc.get("Daylight", 0))
    dark_mask = df["light_label"].astype(str).str.contains("Darkness", case=False, na=False)
    dark_cnt = int(dark_mask.sum())
    desc = (
        f"Daylight accounts for {day_cnt:,} records ({_safe_pct(day_cnt, n):.1f}%) and "
        f"Darkness conditions for {dark_cnt:,} records ({_safe_pct(dark_cnt, n):.1f}%)."
    )
    if "severity_label" in df.columns and dark_cnt >= 20:
        unlit_mask = df["light_label"].astype(str).str.contains("no lighting", case=False, na=False)
        if unlit_mask.sum() >= 20:
            unlit_fat = _safe_pct(
                (df.loc[unlit_mask, "severity_label"].astype(str) == "Fatal").sum(),
                int(unlit_mask.sum()),
            )
            desc += (
                f" Unlit darkness records show a {unlit_fat:.2f}% observed Fatal share "
                f"(unadjusted for rural speed limits or traffic volume)."
            )
    return [{
        "title": "Lighting Conditions",
        "metric": f"{_safe_pct(dark_cnt, n):.1f}% in darkness",
        "description": desc,
        "category": "lighting",
        "icon": "💡",
        "accent": COLORS["dark_blue"],
    }]


def generate_geographic_insights(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Generate police-force region concentration insights."""
    if df.empty or "region_label" not in df.columns:
        return []
    n = len(df)
    vc = df["region_label"].astype(str).value_counts()
    if vc.empty:
        return []
    top_reg = str(vc.index[0])
    top_cnt = int(vc.iloc[0])
    top3_cnt = int(vc.head(3).sum())
    return [{
        "title": "Regional Observation Concentration",
        "metric": f"{top_reg}",
        "description": (
            f"{top_reg} recorded the highest historical count ({top_cnt:,} collisions, "
            f"{_safe_pct(top_cnt, n):.1f}%). The top 3 reporting forces represent "
            f"{_safe_pct(top3_cnt, n):.1f}% of selected records; population and traffic volume "
            f"strongly influence raw regional totals."
        ),
        "category": "geography",
        "icon": "🗺️",
        "accent": COLORS["royal_blue"],
    }]


def generate_model_insights(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    """Generate concise insights from actual saved ML evaluation results."""
    insights: list[dict[str, Any]] = []

    reg = metrics.get("regression")
    if reg:
        best = reg.get("best_model", "N/A")
        bm = reg.get("best_model_metrics", {})
        insights.append({
            "title": "Best Trend Model",
            "metric": f"{best}",
            "description": (
                f"Achieved test RMSE of {bm.get('test_RMSE', 'N/A')}, MAE of "
                f"{bm.get('test_MAE', 'N/A')}, and R² of {bm.get('test_R2', 'N/A')} "
                f"on the chronological holdout period ({reg.get('test_period', '')})."
            ),
            "category": "model",
            "icon": "📈",
            "accent": COLORS["royal_blue"],
        })

    clf = metrics.get("classification")
    if clf:
        best_c = clf.get("best_model", "N/A")
        ev = clf.get("best_model_evaluation", {})
        pc = ev.get("per_class", {})
        if pc:
            lowest_cls = min(pc.items(), key=lambda kv: kv[1]["recall"])
            insights.append({
                "title": "Classification Recall Watch",
                "metric": f"Lowest: {lowest_cls[0]} ({lowest_cls[1]['recall']:.1%})",
                "description": (
                    f"{best_c} reached {ev.get('accuracy', 0):.1%} accuracy and "
                    f"{ev.get('macro_f1', 0):.3f} macro F1. {lowest_cls[0]} has the lowest "
                    f"recall ({lowest_cls[1]['recall']:.1%}) — reflecting strong class imbalance "
                    f"and limits of pre-outcome features alone."
                ),
                "category": "model",
                "icon": "🎯",
                "accent": COLORS["orange"],
            })

    clu = metrics.get("clustering")
    if clu:
        insights.append({
            "title": "Pattern Discovery Result",
            "metric": f"K = {clu.get('best_k')} (Sil {clu.get('silhouette_score')})",
            "description": (
                f"K-Means grouped {clu.get('observations_analysed', 0):,} sampled collisions "
                f"into {clu.get('best_k')} distinct historical profiles (Davies–Bouldin: "
                f"{clu.get('davies_bouldin_index')}). Clusters are descriptive, not future hotspots."
            ),
            "category": "model",
            "icon": "🧩",
            "accent": COLORS["teal"],
        })

    return insights


def generate_overview_findings(
    df: pd.DataFrame,
    metrics: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return 6 curated dynamic Key Findings cards for the Overview Dashboard."""
    if df.empty:
        return []
    cards: list[dict[str, Any]] = []
    cards.extend(generate_temporal_insights(df)[:2])
    cards.extend(generate_severity_insights(df)[:1])
    cards.extend(generate_road_insights(df)[:1])
    cards.extend(generate_lighting_insights(df)[:1])
    if metrics and metrics.get("classification"):
        cards.extend(generate_model_insights(metrics)[1:2])
    else:
        cards.extend(generate_geographic_insights(df)[:1])
    return cards[:6]
