"""Data preprocessing pipeline for SafeRoad (UK DfT STATS19 collisions)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    CLEANED_PARQUET_PATH,
    DAY_OF_WEEK_MAP,
    FIRST_ROAD_CLASS_MAP,
    JUNCTION_CONTROL_MAP,
    JUNCTION_DETAIL_MAP,
    LIGHT_CONDITIONS_MAP,
    POLICE_FORCE_MAP,
    PREPROCESSING_OBJECTS_PATH,
    RAW_DATA_PATH,
    REPORTS_DIR,
    ROAD_SURFACE_MAP,
    ROAD_TYPE_MAP,
    SEVERITY_MAP,
    URBAN_RURAL_MAP,
    WEATHER_CONDITIONS_MAP,
    ensure_directories,
)

# UK bounding box for coordinate validation (Great Britain + offshore islands)
UK_LAT_RANGE = (49.5, 61.5)
UK_LON_RANGE = (-8.8, 2.2)

SENTINEL_CHECK_COLS = [
    "first_road_class",
    "road_type",
    "speed_limit",
    "junction_detail_historic",
    "junction_detail",
    "junction_control",
    "second_road_class",
    "second_road_number",
    "pedestrian_crossing",
    "light_conditions",
    "weather_conditions",
    "road_surface_conditions",
    "special_conditions_at_site",
    "carriageway_hazards",
    "urban_or_rural_area",
    "trunk_road_flag",
    "local_authority_district",
]


def discover_schema(df: pd.DataFrame) -> dict[str, Any]:
    """Automatically inspect all columns and classify their types dynamically."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    weather_col = next((c for c in df.columns if "weather" in c.lower()), None)
    light_col = next((c for c in df.columns if "light" in c.lower()), None)
    surface_col = next((c for c in df.columns if "surface" in c.lower()), None)

    return {
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "columns": list(df.columns),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "detected_columns": {
            "weather": weather_col,
            "lighting": light_col,
            "road_surface": surface_col,
        },
    }


def build_missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    """Report both explicit NaN values and STATS19 '-1' sentinel missing codes."""
    rows = []
    n = len(df)
    for col in df.columns:
        nan_count = int(df[col].isna().sum())
        if pd.api.types.is_numeric_dtype(df[col]):
            sentinel_count = int((df[col] == -1).sum())
        else:
            sentinel_count = int((df[col].astype(str) == "-1").sum())
        total_missing = nan_count + sentinel_count
        rows.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "nan_count": nan_count,
                "nan_pct": round(nan_count / n * 100, 4) if n else 0.0,
                "sentinel_minus1_count": sentinel_count,
                "sentinel_minus1_pct": round(sentinel_count / n * 100, 2) if n else 0.0,
                "effective_missing_pct": round(total_missing / n * 100, 2) if n else 0.0,
                "nunique": int(df[col].nunique(dropna=True)),
            }
        )
    report = pd.DataFrame(rows).sort_values(
        by=["effective_missing_pct", "nan_count"], ascending=False
    )
    return report.reset_index(drop=True)


def build_duplicate_report(df: pd.DataFrame) -> dict[str, Any]:
    """Identify full-row and primary-key duplicate records."""
    full_dups = int(df.duplicated().sum())
    id_dups = (
        int(df["collision_index"].duplicated().sum())
        if "collision_index" in df.columns
        else 0
    )
    return {
        "total_rows": int(len(df)),
        "exact_duplicate_rows": full_dups,
        "duplicate_collision_index": id_dups,
    }


def _map_with_fallback(series: pd.Series, mapping: dict[int, str], default: str = "Unknown") -> pd.Series:
    mapped = series.map(mapping)
    return mapped.fillna(default).astype(str)


def clean_collisions_dataframe(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Clean raw STATS19 dataset while preserving all useful observations.
    Never overwrites the source CSV.
    """
    df = raw_df.copy()
    cleaning_notes: list[str] = []

    # 1. Exact duplicate removal (only if present)
    exact_dups = int(df.duplicated().sum())
    if exact_dups > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        cleaning_notes.append(f"Removed {exact_dups:,} exact duplicate rows.")
    else:
        cleaning_notes.append("No exact duplicate rows detected; all records retained.")

    # 2. Parse date and time
    parsed_date = pd.to_datetime(df["date"], format="%d/%m/%Y", errors="coerce")
    bad_dates = int(parsed_date.isna().sum())
    if bad_dates > 0:
        parsed_date = parsed_date.fillna(pd.to_datetime(df["date"], errors="coerce", dayfirst=True))
    df["parsed_date"] = parsed_date
    df["month"] = parsed_date.dt.month.astype("Int64")
    df["month_name"] = parsed_date.dt.strftime("%b")
    df["year_month"] = parsed_date.dt.to_period("M").astype(str)
    df["quarter"] = parsed_date.dt.quarter.astype("Int64")
    cleaning_notes.append(
        f"Parsed 'date' column (DD/MM/YYYY); unparseable dates: {bad_dates}."
    )

    time_str = df["time"].astype(str).str.strip()
    time_parts = time_str.str.extract(r"^(?P<hh>\d{1,2}):(?P<mm>\d{2})$")
    hour = pd.to_numeric(time_parts["hh"], errors="coerce")
    minute = pd.to_numeric(time_parts["mm"], errors="coerce")
    valid_time = hour.between(0, 23) & minute.between(0, 59)
    invalid_time_count = int((~valid_time).sum())
    df["hour"] = hour.where(valid_time, np.nan)
    df["minute"] = minute.where(valid_time, np.nan)
    df["time_of_day"] = pd.cut(
        df["hour"],
        bins=[-1, 5, 11, 16, 20, 23],
        labels=["Night (00–05)", "Morning (06–11)", "Afternoon (12–16)", "Evening (17–20)", "Late Night (21–23)"],
    ).astype(str)
    df.loc[df["hour"].isna(), "time_of_day"] = "Unknown"
    df["is_weekend"] = df["day_of_week"].isin([1, 7]).astype(int)
    cleaning_notes.append(
        f"Parsed 'time' into hour/minute/time_of_day; invalid times: {invalid_time_count}."
    )

    # 3. Validate geographical coordinates without dropping records
    if "latitude" in df.columns and "longitude" in df.columns:
        valid_coord = (
            df["latitude"].between(*UK_LAT_RANGE)
            & df["longitude"].between(*UK_LON_RANGE)
        )
        df["valid_coords"] = valid_coord.fillna(False)
        invalid_coord_count = int((~df["valid_coords"]).sum())
        cleaning_notes.append(
            f"Validated UK coordinates (lat {UK_LAT_RANGE}, lon {UK_LON_RANGE}); "
            f"{invalid_coord_count:,} records missing/invalid coords retained for non-spatial analytics."
        )
    else:
        df["valid_coords"] = False

    # 4. Validate speed limit (invalid sentinel -1 -> NaN for numeric analysis, 'Unknown' label)
    if "speed_limit" in df.columns:
        df["speed_limit_clean"] = df["speed_limit"].where(df["speed_limit"] > 0, np.nan)
        df["speed_limit_label"] = df["speed_limit_clean"].apply(
            lambda v: f"{int(v)} mph" if pd.notna(v) else "Unknown"
        )

    # 5. Human-readable label columns derived from STATS19 codes
    if "collision_severity" in df.columns:
        df["severity_label"] = _map_with_fallback(df["collision_severity"], SEVERITY_MAP)
    if "day_of_week" in df.columns:
        df["day_name"] = _map_with_fallback(df["day_of_week"], DAY_OF_WEEK_MAP)
    if "road_type" in df.columns:
        df["road_type_label"] = _map_with_fallback(df["road_type"], ROAD_TYPE_MAP)
    if "first_road_class" in df.columns:
        df["first_road_class_label"] = _map_with_fallback(
            df["first_road_class"], FIRST_ROAD_CLASS_MAP
        )
    if "junction_detail" in df.columns:
        df["junction_detail_label"] = _map_with_fallback(
            df["junction_detail"], JUNCTION_DETAIL_MAP
        )
    if "junction_control" in df.columns:
        df["junction_control_label"] = _map_with_fallback(
            df["junction_control"], JUNCTION_CONTROL_MAP
        )
    if "light_conditions" in df.columns:
        df["light_label"] = _map_with_fallback(df["light_conditions"], LIGHT_CONDITIONS_MAP)
    if "weather_conditions" in df.columns:
        df["weather_label"] = _map_with_fallback(df["weather_conditions"], WEATHER_CONDITIONS_MAP)
    if "road_surface_conditions" in df.columns:
        df["road_surface_label"] = _map_with_fallback(
            df["road_surface_conditions"], ROAD_SURFACE_MAP
        )
    if "urban_or_rural_area" in df.columns:
        df["area_type_label"] = _map_with_fallback(df["urban_or_rural_area"], URBAN_RURAL_MAP)
    if "police_force" in df.columns:
        df["region_label"] = df["police_force"].map(
            lambda x: POLICE_FORCE_MAP.get(int(x), f"Force {int(x)}")
            if pd.notna(x)
            else "Unknown"
        )

    # Flag invalid numerical counts if any
    for cnt_col in ["number_of_vehicles", "number_of_casualties"]:
        if cnt_col in df.columns:
            neg = int((df[cnt_col] < 0).sum())
            if neg > 0:
                df.loc[df[cnt_col] < 0, cnt_col] = np.nan
                cleaning_notes.append(f"Replaced {neg} negative values in '{cnt_col}' with NaN.")

    # Compact category dtypes for fast filtering & smaller parquet size
    cat_cols = [
        "severity_label", "day_name", "month_name", "time_of_day",
        "road_type_label", "first_road_class_label", "junction_detail_label",
        "junction_control_label", "light_label", "weather_label",
        "road_surface_label", "area_type_label", "region_label",
        "speed_limit_label",
    ]
    for c in cat_cols:
        if c in df.columns:
            df[c] = df[c].astype("category")

    summary = {
        "rows_raw": int(len(raw_df)),
        "rows_cleaned": int(len(df)),
        "columns_raw": int(raw_df.shape[1]),
        "columns_cleaned": int(df.shape[1]),
        "year_min": int(df["collision_year"].min()),
        "year_max": int(df["collision_year"].max()),
        "date_min": str(df["parsed_date"].min().date()),
        "date_max": str(df["parsed_date"].max().date()),
        "valid_coord_rows": int(df["valid_coords"].sum()),
        "invalid_coord_rows": int((~df["valid_coords"]).sum()),
        "notes": cleaning_notes,
        "processed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return df, summary


def run_preprocessing_pipeline(raw_path: Path = RAW_DATA_PATH) -> dict[str, Any]:
    """Execute complete preprocessing, save cleaned parquet, reports, and metadata."""
    ensure_directories()
    if not raw_path.exists():
        raise FileNotFoundError(f"Dataset not found at {raw_path}")

    raw_df = pd.read_csv(raw_path, low_memory=False)
    schema = discover_schema(raw_df)
    missing_report = build_missing_value_report(raw_df)
    dup_report = build_duplicate_report(raw_df)

    cleaned_df, summary = clean_collisions_dataframe(raw_df)

    # Save cleaned dataset (parquet for speed; never touches raw CSV)
    cleaned_df.to_parquet(CLEANED_PARQUET_PATH, index=False, compression="snappy")

    # Save reports
    missing_report.to_csv(REPORTS_DIR / "missing_value_report.csv", index=False)

    quality_report = {
        "schema": schema,
        "duplicates": dup_report,
        "cleaning_summary": summary,
        "top_sentinel_columns": missing_report[
            missing_report["sentinel_minus1_count"] > 0
        ][["column", "sentinel_minus1_count", "sentinel_minus1_pct"]].to_dict(
            orient="records"
        ),
        "explicit_nan_columns": missing_report[missing_report["nan_count"] > 0][
            ["column", "nan_count", "nan_pct"]
        ].to_dict(orient="records"),
        "year_counts": {
            str(k): int(v)
            for k, v in cleaned_df["collision_year"].value_counts().sort_index().items()
        },
        "severity_counts": {
            str(k): int(v)
            for k, v in cleaned_df["severity_label"].value_counts().items()
        },
    }
    with open(REPORTS_DIR / "data_quality_report.json", "w", encoding="utf-8") as f:
        json.dump(quality_report, f, indent=2)

    with open(REPORTS_DIR / "duplicate_report.json", "w", encoding="utf-8") as f:
        json.dump(dup_report, f, indent=2)

    # Save shared preprocessing lookup objects
    preprocessing_objects = {
        "severity_map": SEVERITY_MAP,
        "day_of_week_map": DAY_OF_WEEK_MAP,
        "road_type_map": ROAD_TYPE_MAP,
        "first_road_class_map": FIRST_ROAD_CLASS_MAP,
        "junction_detail_map": JUNCTION_DETAIL_MAP,
        "junction_control_map": JUNCTION_CONTROL_MAP,
        "light_conditions_map": LIGHT_CONDITIONS_MAP,
        "weather_conditions_map": WEATHER_CONDITIONS_MAP,
        "road_surface_map": ROAD_SURFACE_MAP,
        "urban_rural_map": URBAN_RURAL_MAP,
        "police_force_map": POLICE_FORCE_MAP,
        "uk_lat_range": UK_LAT_RANGE,
        "uk_lon_range": UK_LON_RANGE,
        "schema": schema,
        "summary": summary,
    }
    joblib.dump(preprocessing_objects, PREPROCESSING_OBJECTS_PATH)

    return quality_report


if __name__ == "__main__":
    result = run_preprocessing_pipeline()
    print("Preprocessing completed successfully.")
    print(
        f"Rows: {result['cleaning_summary']['rows_cleaned']:,} | "
        f"Raw Cols: {result['cleaning_summary']['columns_raw']} | "
        f"Cleaned Cols: {result['cleaning_summary']['columns_cleaned']} | "
        f"Years: {result['cleaning_summary']['year_min']}–{result['cleaning_summary']['year_max']}"
    )
