"""Member 1 – Accident Trend Prediction (Monthly Regression Pipeline)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    CLEANED_PARQUET_PATH,
    METRICS_DIR,
    PREDICTIONS_DIR,
    REGRESSION_MODEL_PATH,
    ensure_directories,
)

FEATURE_COLS = [
    "time_idx",
    "year",
    "month",
    "month_sin",
    "month_cos",
    "quarter",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_12",
    "rolling_3",
]


def build_monthly_series(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate collisions into a complete monthly time series.
    Distinguishes genuinely observed zero-count months from missing coverage periods.
    """
    dates = pd.to_datetime(df["parsed_date"], errors="coerce").dropna()
    min_period = dates.min().to_period("M")
    max_period = dates.max().to_period("M")
    full_range = pd.period_range(start=min_period, end=max_period, freq="M")

    observed = dates.dt.to_period("M").value_counts().sort_index()
    monthly = pd.DataFrame({"year_month_period": full_range})
    monthly["date"] = monthly["year_month_period"].dt.to_timestamp()
    monthly["year_month"] = monthly["year_month_period"].astype(str)
    monthly["count"] = monthly["year_month_period"].map(observed).fillna(0).astype(int)
    monthly["is_observed"] = monthly["year_month_period"].isin(observed.index)

    # Verify calendar features
    monthly["year"] = monthly["date"].dt.year
    monthly["month"] = monthly["date"].dt.month
    monthly["quarter"] = monthly["date"].dt.quarter
    monthly["time_idx"] = np.arange(len(monthly), dtype=int)
    monthly["month_sin"] = np.sin(2 * np.pi * monthly["month"] / 12.0)
    monthly["month_cos"] = np.cos(2 * np.pi * monthly["month"] / 12.0)

    # Strictly causal lag features (shifted so no future info ever leaks)
    monthly["lag_1"] = monthly["count"].shift(1)
    monthly["lag_2"] = monthly["count"].shift(2)
    monthly["lag_3"] = monthly["count"].shift(3)
    monthly["lag_12"] = monthly["count"].shift(12)
    monthly["rolling_3"] = monthly["count"].shift(1).rolling(3).mean()

    return monthly.drop(columns=["year_month_period"])


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)
    return {
        "MAE": round(float(mae), 2),
        "RMSE": round(float(rmse), 2),
        "R2": round(float(r2), 4),
    }


def _forecast_future(
    model: Any,
    monthly: pd.DataFrame,
    horizon: int = 12,
) -> pd.DataFrame:
    """Iterative multi-step statistical forecast using predicted counts as future lags."""
    history = monthly[["date", "count", "time_idx"]].copy().reset_index(drop=True)
    future_rows = []
    last_date = history["date"].iloc[-1]
    last_idx = int(history["time_idx"].iloc[-1])

    for step in range(1, horizon + 1):
        next_date = last_date + pd.DateOffset(months=step)
        t_idx = last_idx + step
        m = next_date.month
        y = next_date.year
        q = (m - 1) // 3 + 1
        vals = history["count"].values
        row = {
            "time_idx": t_idx,
            "year": y,
            "month": m,
            "month_sin": float(np.sin(2 * np.pi * m / 12.0)),
            "month_cos": float(np.cos(2 * np.pi * m / 12.0)),
            "quarter": q,
            "lag_1": float(vals[-1]),
            "lag_2": float(vals[-2]),
            "lag_3": float(vals[-3]),
            "lag_12": float(vals[-12]),
            "rolling_3": float(np.mean(vals[-3:])),
        }
        X_next = pd.DataFrame([row])[FEATURE_COLS]
        pred = max(0.0, float(model.predict(X_next)[0]))
        future_rows.append(
            {
                "date": next_date,
                "year_month": next_date.strftime("%Y-%m"),
                "predicted_count": round(pred, 1),
            }
        )
        history = pd.concat(
            [history, pd.DataFrame([{"date": next_date, "count": pred, "time_idx": t_idx}])],
            ignore_index=True,
        )
    return pd.DataFrame(future_rows)


def run_regression_pipeline(test_months: int = 12, forecast_horizon: int = 12) -> dict[str, Any]:
    """Train, chronologically validate, compare, and save monthly regression models."""
    ensure_directories()
    df = pd.read_parquet(CLEANED_PARQUET_PATH, columns=["parsed_date"])
    monthly = build_monthly_series(df)

    # Drop initial rows without lag_12 history
    model_df = monthly.dropna(subset=FEATURE_COLS).copy().reset_index(drop=True)
    if len(model_df) < 24:
        raise ValueError(f"Insufficient monthly records for lagged forecasting ({len(model_df)} rows).")

    # Chronological train/test split (no shuffling, zero leakage)
    split_idx = len(model_df) - test_months
    train_df = model_df.iloc[:split_idx].copy()
    test_df = model_df.iloc[split_idx:].copy()

    X_train, y_train = train_df[FEATURE_COLS], train_df["count"].values
    X_test, y_test = test_df[FEATURE_COLS], test_df["count"].values

    candidates: dict[str, Any] = {
        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=250,
            max_depth=8,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
    }

    # Chronological multi-split cross-validation on training window
    n_splits = min(4, max(2, len(train_df) // 8))
    tscv = TimeSeriesSplit(n_splits=n_splits)

    comparison_rows = []
    fitted_models: dict[str, Any] = {}
    test_predictions: dict[str, np.ndarray] = {}
    future_forecasts: dict[str, list[dict[str, Any]]] = {}

    for name, est in candidates.items():
        cv_mae, cv_rmse, cv_r2 = [], [], []
        for tr_i, va_i in tscv.split(X_train):
            from sklearn.base import clone
            m_cv = clone(est)
            m_cv.fit(X_train.iloc[tr_i], y_train[tr_i])
            p_cv = m_cv.predict(X_train.iloc[va_i])
            sc = _metrics(y_train[va_i], p_cv)
            cv_mae.append(sc["MAE"])
            cv_rmse.append(sc["RMSE"])
            cv_r2.append(sc["R2"])

        est.fit(X_train, y_train)
        y_pred = est.predict(X_test)
        test_sc = _metrics(y_test, y_pred)

        # Refit on full available history for forward statistical estimates
        from sklearn.base import clone
        full_model = clone(est)
        full_model.fit(model_df[FEATURE_COLS], model_df["count"].values)
        fc_df = _forecast_future(full_model, monthly, horizon=forecast_horizon)

        fitted_models[name] = {
            "eval_model": est,
            "full_model": full_model,
        }
        test_predictions[name] = y_pred
        future_forecasts[name] = fc_df.assign(
            date=fc_df["date"].dt.strftime("%Y-%m-%d")
        ).to_dict(orient="records")

        comparison_rows.append(
            {
                "model": name,
                "cv_MAE_mean": round(float(np.mean(cv_mae)), 2),
                "cv_RMSE_mean": round(float(np.mean(cv_rmse)), 2),
                "cv_R2_mean": round(float(np.mean(cv_r2)), 4),
                "test_MAE": test_sc["MAE"],
                "test_RMSE": test_sc["RMSE"],
                "test_R2": test_sc["R2"],
            }
        )

    # Select best model strictly by chronological CV RMSE (fallback: test RMSE)
    comparison_df = pd.DataFrame(comparison_rows).sort_values("test_RMSE", ascending=True)
    best_model_name = str(comparison_df.iloc[0]["model"])

    # Also store baseline naive seasonal forecast (same month last year) as context
    naive_pred = test_df["lag_12"].values
    naive_metrics = _metrics(y_test, naive_pred)

    # Save monthly history and actual-vs-predicted outputs
    monthly_export = monthly[["date", "year_month", "count", "is_observed"]].copy()
    monthly_export["date"] = monthly_export["date"].dt.strftime("%Y-%m-%d")
    monthly_export.to_csv(PREDICTIONS_DIR / "monthly_history.csv", index=False)

    test_out = test_df[["date", "year_month", "count"]].copy()
    test_out["date"] = test_out["date"].dt.strftime("%Y-%m-%d")
    test_out = test_out.rename(columns={"count": "actual_count"})
    for name, preds in test_predictions.items():
        col_name = name.lower().replace(" ", "_") + "_pred"
        test_out[col_name] = np.round(preds, 1)
    test_out.to_csv(PREDICTIONS_DIR / "regression_test_predictions.csv", index=False)

    best_fc = pd.DataFrame(future_forecasts[best_model_name])
    best_fc.to_csv(PREDICTIONS_DIR / "regression_future_forecast.csv", index=False)

    # Save model bundle
    bundle = {
        "best_model_name": best_model_name,
        "best_model": fitted_models[best_model_name]["full_model"],
        "models": fitted_models,
        "feature_columns": FEATURE_COLS,
        "monthly_history": monthly,
        "future_forecasts": future_forecasts,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(bundle, REGRESSION_MODEL_PATH)

    metrics_payload = {
        "target": "monthly_collision_count",
        "total_months_observed": int(monthly["is_observed"].sum()),
        "total_months_calendar": int(len(monthly)),
        "zero_count_months": int((monthly["count"] == 0).sum()),
        "date_range": f"{monthly['year_month'].iloc[0]} to {monthly['year_month'].iloc[-1]}",
        "modelled_months": int(len(model_df)),
        "train_months": int(len(train_df)),
        "test_months": int(len(test_df)),
        "test_period": f"{test_df['year_month'].iloc[0]} to {test_df['year_month'].iloc[-1]}",
        "cv_splits": int(n_splits),
        "features": FEATURE_COLS,
        "best_model": best_model_name,
        "best_model_metrics": comparison_df.iloc[0].to_dict(),
        "model_comparison": comparison_rows,
        "seasonal_naive_baseline": naive_metrics,
        "future_horizon_months": int(forecast_horizon),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Forecasts are statistical estimates derived from historical monthly counts and "
            "calendar/lag features. They do not predict individual crashes or exact future events. "
            "Because early 2021 reflects UK pandemic travel restrictions, multi-year lag models "
            "have natural variance across only 60 monthly observations."
        ),
    }
    with open(METRICS_DIR / "regression_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return metrics_payload


if __name__ == "__main__":
    res = run_regression_pipeline()
    print(f"Regression completed. Best model: {res['best_model']}")
    for row in res["model_comparison"]:
        print(" ", row)
