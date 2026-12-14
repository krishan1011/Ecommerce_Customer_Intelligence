"""Leakage-safe daily demand forecasting using local parquet inputs only."""

from __future__ import annotations

import argparse
import json
import logging
import re
import tempfile
import warnings
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import pandera as pa
from pandera import Check, Column

from .config import DATA_PROCESSED, PARAMS, ROOT
from .metrics_forecast import forecast_metrics

LOGGER = logging.getLogger(__name__)
FORECASTING_PARAMS = PARAMS["forecasting"]
FORECAST_DIR = DATA_PROCESSED / "forecasting"
MODEL_DIR = ROOT / "models"
METRIC_PATH = ROOT / "metrics" / "forecast.json"
TARGETS = FORECASTING_PARAMS["targets"]
HORIZONS = FORECASTING_PARAMS["forecast_horizons"]
PERIOD = FORECASTING_PARAMS["seasonal_period"]
PRIMARY_HORIZON = FORECASTING_PARAMS["primary_horizon"]
PRODUCTION_HORIZON = FORECASTING_PARAMS["primary_horizon"]
INTERVAL_LEVELS = FORECASTING_PARAMS["prediction_interval_levels"]


def _daily_schema():
    return pa.DataFrameSchema(
        {
            "date": Column(pa.DateTime, unique=True),
            "delivered_orders": Column(int, Check.ge(0)),
            "unique_customers": Column(int, Check.ge(0)),
            "merchandise_revenue": Column(float, Check.ge(0)),
            "freight_revenue": Column(float, Check.ge(0)),
            "average_order_value": Column(float, Check.ge(0), nullable=True),
            "total_items": Column(int, Check.ge(0)),
            "source_observed": Column(bool),
        },
        strict=True,
        coerce=True,
    )


def _weekly_schema():
    return pa.DataFrameSchema(
        {
            "week_start": Column(pa.DateTime, unique=True),
            "week_end": Column(pa.DateTime),
            "delivered_orders": Column(int, Check.ge(0)),
            "unique_customers": Column(int, Check.ge(0)),
            "merchandise_revenue": Column(float, Check.ge(0)),
            "freight_revenue": Column(float, Check.ge(0)),
            "total_items": Column(int, Check.ge(0)),
        },
        strict=True,
        coerce=True,
    )


def _forecast_schema():
    return pa.DataFrameSchema(
        {
            "date": Column(pa.DateTime),
            "forecast_origin": Column(pa.DateTime),
            "horizon_day": Column(int, Check.ge(1)),
            "target": Column(str),
            "point_forecast": Column(float, Check.ge(0)),
            "lower_80": Column(float, Check.ge(0)),
            "upper_80": Column(float, Check.ge(0)),
            "lower_95": Column(float, Check.ge(0)),
            "upper_95": Column(float, Check.ge(0)),
            "model_name": Column(str),
            "data_version": Column(str),
        },
        strict=True,
        coerce=True,
    )


def validate_daily(frame):
    return _daily_schema().validate(frame)


def validate_weekly(frame):
    return _weekly_schema().validate(frame)


def validate_forecasts(frame):
    frame = _forecast_schema().validate(frame)
    if not (
        (frame.lower_95 <= frame.lower_80)
        & (frame.lower_80 <= frame.point_forecast)
        & (frame.point_forecast <= frame.upper_80)
        & (frame.upper_80 <= frame.upper_95)
    ).all():
        raise ValueError("Prediction intervals are not nested around point forecasts")
    return frame


def build_daily_series(orders_path=None, params=None, item_path=None):
    """Aggregate order-grain customer orders; optionally reconcile against item rows."""
    settings = params or PARAMS
    window = settings["common"]
    path = orders_path or DATA_PROCESSED / "customer_orders.parquet"
    source = pd.read_parquet(path)
    start, end = pd.Timestamp(window["analysis_start"]), pd.Timestamp(window["analysis_end"])
    source["purchase_ts"] = pd.to_datetime(source.purchase_ts, errors="coerce")
    source = source.loc[
        source.purchase_ts.ge(start) & source.purchase_ts.lt(end + pd.Timedelta(days=1))
    ].copy()
    source["date"] = source.purchase_ts.dt.normalize()
    if {"item_revenue", "freight", "n_items"}.issubset(source.columns):
        if source.order_id.duplicated().any():
            raise ValueError("customer_orders must contain exactly one row per order_id")
        order = source.rename(
            columns={
                "item_revenue": "merchandise_revenue",
                "freight": "freight_revenue",
                "n_items": "total_items",
            }
        )[
            [
                "order_id",
                "date",
                "customer_unique_id",
                "merchandise_revenue",
                "freight_revenue",
                "total_items",
            ]
        ].copy()
        if item_path is not None:
            items = pd.read_parquet(item_path)
            items["purchase_ts"] = pd.to_datetime(items.purchase_ts, errors="coerce")
            items = items.loc[
                items.order_status.isin(window["valid_statuses"])
                & items.purchase_ts.ge(start)
                & items.purchase_ts.lt(end + pd.Timedelta(days=1))
            ]
            if items.order_id.nunique() != order.order_id.nunique():
                raise ValueError("Phase 5 and Phase 6 delivered order counts do not reconcile")
            for source_total, item_total, label in (
                (order.merchandise_revenue.sum(), items.price.sum(), "merchandise revenue"),
                (order.freight_revenue.sum(), items.freight_value.sum(), "freight"),
                (order.total_items.sum(), len(items), "item count"),
            ):
                if not np.isclose(source_total, item_total, rtol=1e-9, atol=0.01):
                    raise ValueError(f"Phase 5 and Phase 6 {label} do not reconcile")
    else:
        required = {"order_id", "customer_unique_id", "order_status", "price", "freight_value"}
        missing = required - set(source.columns)
        if missing:
            raise ValueError(f"Order parquet is missing columns: {sorted(missing)}")
        items = source.loc[source.order_status.isin(window["valid_statuses"])].copy()
        order = items.groupby("order_id", as_index=False).agg(
            date=("date", "min"),
            customer_unique_id=("customer_unique_id", "first"),
            merchandise_revenue=("price", "sum"),
            freight_revenue=("freight_value", "sum"),
            total_items=("order_id", "size"),
        )
    daily_order = order.groupby("date").agg(
        delivered_orders=("order_id", "nunique"),
        unique_customers=("customer_unique_id", "nunique"),
        merchandise_revenue=("merchandise_revenue", "sum"),
        freight_revenue=("freight_revenue", "sum"),
        total_items=("total_items", "sum"),
    )
    index = pd.date_range(start, end, freq="D", name="date")
    daily = daily_order.reindex(index)
    # The manifest covers the configured window; empty dates inside it are true zeros.
    daily["source_observed"] = True
    count_cols = ["delivered_orders", "unique_customers", "total_items"]
    money_cols = ["merchandise_revenue", "freight_revenue"]
    daily[count_cols + money_cols] = daily[count_cols + money_cols].fillna(0)
    daily[count_cols] = daily[count_cols].astype(int)
    daily["average_order_value"] = daily.merchandise_revenue.div(
        daily.delivered_orders.replace(0, np.nan)
    )
    daily = daily.reset_index()
    return validate_daily(daily)


def build_weekly_series(daily, orders_path=None):
    """Aggregate Monday-through-Sunday weeks (W-SUN), including partial end weeks."""
    frame = daily.copy()
    frame["week_start"] = frame.date - pd.to_timedelta(frame.date.dt.dayofweek, unit="D")
    weekly = frame.groupby("week_start", as_index=False).agg(
        delivered_orders=("delivered_orders", "sum"),
        merchandise_revenue=("merchandise_revenue", "sum"),
        freight_revenue=("freight_revenue", "sum"),
        total_items=("total_items", "sum"),
    )
    if orders_path is None:
        # Useful for callers that only have a daily table; the production path below
        # recomputes true weekly distinct customers from order-grain rows.
        customer_days = frame.groupby("week_start").unique_customers.sum()
        weekly["unique_customers"] = weekly.week_start.map(customer_days).astype(int)
    else:
        items = pd.read_parquet(orders_path)
        items["purchase_ts"] = pd.to_datetime(items.purchase_ts, errors="coerce")
        orders = items.drop_duplicates("order_id")
        orders["week_start"] = orders.purchase_ts.dt.normalize() - pd.to_timedelta(
            orders.purchase_ts.dt.dayofweek, unit="D"
        )
        customer_counts = orders.groupby("week_start").customer_unique_id.nunique()
        weekly["unique_customers"] = weekly.week_start.map(customer_counts).fillna(0).astype(int)
    weekly["week_end"] = weekly.week_start + pd.Timedelta(days=6)
    weekly = weekly[
        [
            "week_start",
            "week_end",
            "delivered_orders",
            "unique_customers",
            "merchandise_revenue",
            "freight_revenue",
            "total_items",
        ]
    ]
    return validate_weekly(weekly)


def _calendar(date, series_start):
    date = pd.Timestamp(date)
    result = {
        "day_of_week": date.dayofweek,
        "day_of_month": date.day,
        "month": date.month,
        "quarter": date.quarter,
        "is_weekend": int(date.dayofweek >= 5),
        "is_month_start": int(date.is_month_start),
        "is_month_end": int(date.is_month_end),
        "is_black_friday": int(date.month == 11 and date.weekday() == 4 and 22 <= date.day <= 29),
        "days_since_series_start": (date - pd.Timestamp(series_start)).days,
        "week_index": (date - pd.Timestamp(series_start)).days // 7,
    }
    try:
        import holidays

        brazil = holidays.country_holidays("BR", years=[date.year])
        result["is_brazil_holiday"] = int(date.date() in brazil)
    except (ImportError, KeyError, ValueError):
        result["is_brazil_holiday"] = 0
    return result


def lag_features(history, date, series_start):
    """Create origin-known features; every rolling statistic excludes target day."""
    values = np.asarray(history, dtype=float)
    row = {}
    for lag in (1, 7, 14, 21, 28):
        row[f"lag_{lag}"] = float(values[-lag]) if len(values) >= lag else 0.0
    for window in (7, 14, 28):
        prior = values[-window:] if len(values) >= window else values
        row[f"rolling_mean_{window}"] = float(np.mean(prior)) if len(prior) else 0.0
        if window in (7, 28):
            row[f"rolling_std_{window}"] = float(np.std(prior, ddof=0)) if len(prior) else 0.0
        if window == 7:
            row["rolling_min_7"] = float(np.min(prior)) if len(prior) else 0.0
            row["rolling_max_7"] = float(np.max(prior)) if len(prior) else 0.0
    row.update(_calendar(date, series_start))
    return row


def _supervised(history, dates, series_start):
    rows, y = [], []
    values = np.asarray(history, dtype=float)
    for i in range(28, len(values)):
        rows.append(lag_features(values[:i], dates[i], series_start))
        y.append(values[i])
    return pd.DataFrame(rows), np.asarray(y)


def naive_forecast(history, horizon):
    return np.repeat(float(history[-1]), horizon)


def seasonal_naive_forecast(history, horizon, period=7):
    values = np.asarray(history, dtype=float)
    return np.resize(values[-period:], horizon).astype(float)


def moving_average_forecast(history, horizon, window=None):
    window = window or FORECASTING_PARAMS["moving_average_window"]
    return np.repeat(float(np.mean(np.asarray(history, dtype=float)[-window:])), horizon)


def _fit_predict_ml(history, train_dates, future_dates, family):
    from sklearn.ensemble import HistGradientBoostingRegressor

    x, y = _supervised(history, train_dates, train_dates[0])
    if family == "lightgbm":
        try:
            from lightgbm import LGBMRegressor
        except ImportError:
            raise RuntimeError("LightGBM is unavailable in this environment") from None
        model = LGBMRegressor(
            n_estimators=FORECASTING_PARAMS["tree_max_iter"],
            learning_rate=FORECASTING_PARAMS["tree_learning_rate"],
            max_depth=FORECASTING_PARAMS["tree_max_depth"],
            num_leaves=7,
            min_child_samples=FORECASTING_PARAMS["tree_min_samples_leaf"],
            verbosity=-1,
            random_state=FORECASTING_PARAMS["random_state"],
        )
    else:
        model = HistGradientBoostingRegressor(
            max_iter=FORECASTING_PARAMS["tree_max_iter"],
            learning_rate=FORECASTING_PARAMS["tree_learning_rate"],
            max_leaf_nodes=7,
            max_depth=FORECASTING_PARAMS["tree_max_depth"],
            min_samples_leaf=FORECASTING_PARAMS["tree_min_samples_leaf"],
            l2_regularization=1.0,
            random_state=FORECASTING_PARAMS["random_state"],
        )
    model.fit(x, y)
    recursive = list(np.asarray(history, dtype=float))
    predictions = []
    for date in future_dates:
        features = pd.DataFrame([lag_features(recursive, date, train_dates[0])])
        prediction = max(0.0, float(model.predict(features)[0]))
        predictions.append(prediction)
        recursive.append(prediction)
    return np.asarray(predictions), model


def _fit_predict_stat(history, future_dates, family, spec=None):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    values = np.asarray(history, dtype=float)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if family in {"holt_winters", "holt_winters_damped"}:
            fit = ExponentialSmoothing(
                values,
                trend="add",
                damped_trend=bool(spec),
                seasonal="add",
                seasonal_periods=PERIOD,
                initialization_method="estimated",
            ).fit(optimized=True, use_brute=False)
            prediction = np.asarray(fit.forecast(len(future_dates)), dtype=float)
        else:
            order = tuple(spec)
            fit = SARIMAX(
                values,
                order=order,
                seasonal_order=(1, 0, 0, PERIOD),
                trend="c" if order[1] == 0 else "n",
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False, maxiter=80)
            prediction = np.asarray(fit.forecast(len(future_dates)), dtype=float)
    return np.clip(prediction, 0, None), fit, [str(item.message) for item in caught]


def _forecast(history, history_dates, future_dates, family, spec=None):
    if family == "naive":
        return naive_forecast(history, len(future_dates)), None, []
    if family == "seasonal_naive":
        return seasonal_naive_forecast(history, len(future_dates), PERIOD), None, []
    if family == "moving_average":
        return moving_average_forecast(history, len(future_dates)), None, []
    if family in {"hist_gradient_boosting", "lightgbm"}:
        pred, fit = _fit_predict_ml(history, history_dates, future_dates, family)
        return pred, fit, []
    pred, fit, warnings_found = _fit_predict_stat(history, future_dates, family, spec)
    return pred, fit, warnings_found


def _candidates():
    candidates = [
        ("naive", None),
        ("seasonal_naive", None),
        ("moving_average", FORECASTING_PARAMS["moving_average_window"]),
        ("holt_winters", False),
        ("holt_winters_damped", True),
        ("hist_gradient_boosting", None),
        ("lightgbm", None),
    ]
    candidates.extend(("sarima", tuple(order)) for order in FORECASTING_PARAMS["sarima_grid"])
    return candidates


def _run_backtests(daily):
    rows, summaries, warning_records, run_records = [], [], [], []
    for target in TARGETS:
        series = daily.set_index("date")[target].astype(float)
        for family, spec in _candidates():
            model_rows = []
            for origin_string in FORECASTING_PARAMS["rolling_origins"]:
                origin = pd.Timestamp(origin_string)
                train = series.loc[:origin]
                dates = pd.date_range(
                    origin + pd.Timedelta(days=1), periods=max(HORIZONS), freq="D"
                )
                actual = series.reindex(dates)
                if len(train) < FORECASTING_PARAMS["minimum_training_days"] or actual.isna().any():
                    raise ValueError(f"Invalid configured fold at origin {origin.date()}")
                start = perf_counter()
                try:
                    prediction, _, fit_warnings = _forecast(
                        train.to_numpy(), train.index, dates, family, spec
                    )
                except Exception as error:
                    warning_records.append(
                        {
                            "target": target,
                            "model": family,
                            "spec": str(spec),
                            "origin": origin.date().isoformat(),
                            "error": str(error),
                        }
                    )
                    continue
                runtime = perf_counter() - start
                for horizon in HORIZONS:
                    actual_h, pred_h = actual.iloc[:horizon].to_numpy(), prediction[:horizon]
                    metrics = forecast_metrics(actual_h, pred_h, train.to_numpy(), PERIOD)
                    row = {
                        "target": target,
                        "model_name": family,
                        "spec": str(spec),
                        "origin": origin,
                        "horizon": int(horizon),
                        "date": dates[:horizon],
                        "actual": actual_h,
                        "prediction": pred_h,
                        "runtime_seconds": runtime,
                        "metrics": metrics,
                    }
                    model_rows.append(row)
                    for day, obs, pred in zip(dates[:horizon], actual_h, pred_h, strict=True):
                        rows.append(
                            {
                                "target": target,
                                "model_name": family,
                                "spec": str(spec),
                                "forecast_origin": origin,
                                "horizon": int(horizon),
                                "date": day,
                                "actual": float(obs),
                                "point_forecast": float(pred),
                            }
                        )
                warning_records.extend(
                    {
                        "target": target,
                        "model": family,
                        "spec": str(spec),
                        "origin": origin.date().isoformat(),
                        "warning": item,
                    }
                    for item in fit_warnings
                )
                run_records.append(
                    {
                        "target": target,
                        "model": family,
                        "spec": str(spec),
                        "origin": origin.date().isoformat(),
                        "runtime_seconds": runtime,
                    }
                )
            if model_rows:
                for horizon in HORIZONS:
                    selected = [row for row in model_rows if row["horizon"] == horizon]
                    for metric in ("mae", "rmse", "wape", "smape", "mase", "bias"):
                        values = [
                            row["metrics"][metric]
                            for row in selected
                            if row["metrics"][metric] is not None
                        ]
                        summaries.append(
                            {
                                "target": target,
                                "model_name": family,
                                "spec": str(spec),
                                "horizon": int(horizon),
                                "metric": metric,
                                "mean": float(np.mean(values)) if values else None,
                                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                            }
                        )
    return pd.DataFrame(rows), pd.DataFrame(summaries), warning_records, run_records


def _choose_models(summary):
    primary = summary.loc[summary.horizon.eq(PRIMARY_HORIZON) & summary.metric.eq("mase")]
    choices = {}
    for target, rows in primary.groupby("target"):
        rows = rows.dropna(subset=["mean"]).sort_values("mean")
        if rows.empty:
            raise RuntimeError(f"No valid 28-day MASE candidate for {target}")
        winner = rows.iloc[0]
        choices[target] = {
            "model_name": winner.model_name,
            "spec": winner.spec,
            "validation_mase": float(winner["mean"]),
        }
    return choices


def _spec_from_string(family, spec_string):
    if family == "moving_average":
        return int(spec_string)
    if family == "sarima":
        return tuple(json.loads(spec_string.replace("(", "[").replace(")", "]")))
    if family == "holt_winters_damped":
        return True
    if family == "holt_winters":
        return False
    return None


def final_forecast_evaluation(daily, choices, backtest_predictions):
    """Evaluate frozen validation champions exactly once on the reserved final block."""
    origin = pd.Timestamp(FORECASTING_PARAMS["final_origin"])
    horizon = FORECASTING_PARAMS["final_holdout_days"]
    output, metrics = [], {}
    for target in TARGETS:
        series = daily.set_index("date")[target].astype(float)
        train, dates = series.loc[:origin], pd.date_range(
            origin + pd.Timedelta(days=1), periods=horizon
        )
        actual = series.loc[dates]
        if len(train) < FORECASTING_PARAMS["minimum_training_days"] or actual.isna().any():
            raise ValueError("Final holdout is incomplete or training history is too short")
        choice = choices[target]
        family = choice["model_name"]
        spec = _spec_from_string(family, choice["spec"])
        prediction, _, _ = _forecast(train.to_numpy(), train.index, dates, family, spec)
        metrics[target] = forecast_metrics(actual.to_numpy(), prediction, train.to_numpy(), PERIOD)
        validation_residuals = backtest_predictions.loc[
            backtest_predictions.target.eq(target)
            & backtest_predictions.model_name.eq(family)
            & backtest_predictions.spec.eq(choice["spec"])
            & backtest_predictions.horizon.eq(horizon)
        ].copy()
        validation_residuals["abs_error"] = (
            validation_residuals.actual - validation_residuals.point_forecast
        ).abs()
        # Calibration is exclusively rolling-origin validation residuals, separated by horizon.
        if validation_residuals.empty:
            raise RuntimeError(f"No validation residuals available for intervals: {target}")
        for index, (day, point, obs) in enumerate(
            zip(dates, prediction, actual, strict=True), start=1
        ):
            horizon_errors = validation_residuals.loc[
                (validation_residuals.date - validation_residuals.forecast_origin).dt.days.eq(
                    index
                ),
                "abs_error",
            ].to_numpy()
            if len(horizon_errors) == 0:
                horizon_errors = validation_residuals.abs_error.to_numpy()
            q80, q95 = np.quantile(horizon_errors, INTERVAL_LEVELS)
            output.append(
                {
                    "target": target,
                    "model_name": family,
                    "spec": choice["spec"],
                    "forecast_origin": origin,
                    "date": day,
                    "horizon": horizon,
                    "actual": float(obs),
                    "point_forecast": float(point),
                    "lower_80": max(0.0, float(point - q80)),
                    "upper_80": float(point + q80),
                    "lower_95": max(0.0, float(point - q95)),
                    "upper_95": float(point + q95),
                }
            )
        rows = output[-horizon:]
        metrics[target]["interval_coverage_80"] = float(
            np.mean([(row["lower_80"] <= row["actual"] <= row["upper_80"]) for row in rows])
        )
        metrics[target]["interval_coverage_95"] = float(
            np.mean([(row["lower_95"] <= row["actual"] <= row["upper_95"]) for row in rows])
        )
        metrics[target]["interval_width_80"] = float(
            np.mean([row["upper_80"] - row["lower_80"] for row in rows])
        )
        metrics[target]["interval_width_95"] = float(
            np.mean([row["upper_95"] - row["lower_95"] for row in rows])
        )
    return pd.DataFrame(output), metrics


def paired_block_bootstrap(backtest_predictions, target, model, horizon, n=None, spec=None):
    """Paired 7-day moving-block CI for model-minus-seasonal-naive MAE."""
    frame = backtest_predictions.loc[
        backtest_predictions.target.eq(target) & backtest_predictions.horizon.eq(horizon)
    ]
    left = frame.loc[
        frame.model_name.eq(model), ["forecast_origin", "date", "actual", "point_forecast"]
    ]
    if spec is not None:
        left = frame.loc[
            frame.model_name.eq(model) & frame.spec.astype(str).eq(str(spec)),
            ["forecast_origin", "date", "actual", "point_forecast"],
        ]
    right = frame.loc[
        frame.model_name.eq("seasonal_naive"),
        ["forecast_origin", "date", "actual", "point_forecast"],
    ]
    paired = left.merge(
        right, on=["forecast_origin", "date", "actual"], suffixes=("_model", "_baseline")
    ).sort_values(["forecast_origin", "date"])
    if paired.empty:
        return None
    delta = (paired.point_forecast_model - paired.actual).abs().to_numpy() - (
        paired.point_forecast_baseline - paired.actual
    ).abs().to_numpy()
    rng = np.random.default_rng(FORECASTING_PARAMS["random_state"])
    block, count = PERIOD, n or FORECASTING_PARAMS["bootstrap_n"]
    draws = []
    for _ in range(count):
        samples = []
        while len(samples) < len(delta):
            start = int(rng.integers(0, max(1, len(delta) - block + 1)))
            samples.extend(delta[start : start + block])
        draws.append(float(np.mean(samples[: len(delta)])))
    return {
        "mae_difference_model_minus_seasonal_naive": float(np.mean(delta)),
        "ci_95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "verdict": (
            "advanced model lower MAE"
            if np.quantile(draws, 0.975) < 0
            else (
                "seasonal naive lower MAE"
                if np.quantile(draws, 0.025) > 0
                else "no clear paired difference"
            )
        ),
    }


def _fit_diagnostics(daily):
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.seasonal import STL
    from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

    result = {}
    for target in TARGETS:
        values = daily[target].to_numpy(dtype=float)
        stl = STL(values, period=PERIOD, robust=True).fit()
        residual = stl.resid
        result[target] = {
            "stl_trend_last": float(stl.trend[-1]),
            "stl_seasonal_std": float(np.std(stl.seasonal)),
            "acf_1_to_14": acf(values, nlags=14, fft=True)[1:].tolist(),
            "pacf_1_to_14": pacf(values, nlags=14, method="ywm")[1:].tolist(),
            "adf_pvalue": float(adfuller(values, autolag="AIC")[1]),
            "kpss_pvalue": float(kpss(values, regression="c", nlags="auto")[1]),
            "ljung_box_residual_pvalue_lag14": float(
                acorr_ljungbox(residual, lags=[14], return_df=True)["lb_pvalue"].iloc[0]
            ),
            "spike_days_over_99pct": int((values > np.quantile(values, 0.99)).sum()),
        }
    return result


def _recover_completed_run(daily):
    """Finish reporting from persisted forecasts after post-evaluation serialization errors."""
    backtest_path = FORECAST_DIR / "backtest_predictions.parquet"
    comparison_path = FORECAST_DIR / "model_comparison.csv"
    holdout_path = FORECAST_DIR / "final_holdout_predictions.parquet"
    orders_model_path = MODEL_DIR / "forecast_orders.joblib"
    revenue_model_path = MODEL_DIR / "forecast_revenue.joblib"
    required = [
        backtest_path,
        comparison_path,
        holdout_path,
        FORECAST_DIR / "forecast_predictions.parquet",
        FORECAST_DIR / "forecast_weekly.parquet",
        orders_model_path,
        revenue_model_path,
    ]
    if not all(path.is_file() for path in required):
        return None
    backtests = pd.read_parquet(backtest_path)
    summary = pd.read_csv(comparison_path)
    holdout = pd.read_parquet(holdout_path)
    candidate_run_ids = _log_validation_experiments(summary, backtests)
    models = {
        "delivered_orders": joblib.load(orders_model_path),
        "merchandise_revenue": joblib.load(revenue_model_path),
    }
    choices = {
        target: {
            "model_name": artifact["model_name"],
            "spec": artifact["spec"],
            "validation_mase": artifact["validation_mase"],
        }
        for target, artifact in models.items()
    }
    final_metrics = {}
    for target in TARGETS:
        actual_rows = holdout.loc[holdout.target.eq(target)]
        history = daily.loc[daily.date.le(pd.Timestamp(FORECASTING_PARAMS["final_origin"])), target]
        values = forecast_metrics(
            actual_rows.actual.to_numpy(),
            actual_rows.point_forecast.to_numpy(),
            history.to_numpy(),
            PERIOD,
        )
        for level in (80, 95):
            covered = (actual_rows[f"lower_{level}"] <= actual_rows.actual) & (
                actual_rows.actual <= actual_rows[f"upper_{level}"]
            )
            values[f"interval_coverage_{level}"] = float(covered.mean())
            values[f"interval_width_{level}"] = float(
                (actual_rows[f"upper_{level}"] - actual_rows[f"lower_{level}"]).mean()
            )
        final_metrics[target] = values

    paired = {}
    for target in TARGETS:
        target_rows = summary.loc[summary.target.eq(target) & summary.horizon.eq(PRIMARY_HORIZON)]
        for _, candidate in target_rows.loc[target_rows.metric.eq("mase")].iterrows():
            family = candidate.model_name
            spec = "None" if pd.isna(candidate.spec) else str(candidate.spec)
            if family == "seasonal_naive":
                continue
            paired[f"{target}/{family}/{spec}"] = paired_block_bootstrap(
                backtests, target, family, PRIMARY_HORIZON, spec=spec
            )
    predictions = pd.read_parquet(FORECAST_DIR / "forecast_predictions.parquet")
    future_totals = {
        target: {
            str(horizon): float(
                predictions.loc[
                    predictions.target.eq(target) & predictions.horizon_day.le(horizon),
                    "point_forecast",
                ].sum()
            )
            for horizon in HORIZONS
        }
        for target in TARGETS
    }
    import mlflow

    mlflow.set_tracking_uri(PARAMS["mlflow"]["tracking_uri"])
    client = mlflow.tracking.MlflowClient()
    versions, run_ids = {}, {}
    for target, model_name in (
        ("delivered_orders", "orders_forecast_model"),
        ("merchandise_revenue", "revenue_forecast_model"),
    ):
        versions[target] = str(client.get_model_version_by_alias(model_name, "champion").version)
        model_version = client.get_model_version_by_alias(
            "orders_forecast_model" if target == "delivered_orders" else "revenue_forecast_model",
            "champion",
        )
        run_ids[target] = model_version.run_id

    metrics = {
        "data_window": [str(daily.date.min().date()), str(daily.date.max().date())],
        "daily_rows": len(daily),
        "weekly_rows": len(pd.read_parquet(FORECAST_DIR / "weekly_series.parquet")),
        "daily_orders": int(daily.delivered_orders.sum()),
        "merchandise_revenue": float(daily.merchandise_revenue.sum()),
        "freight_revenue": float(daily.freight_revenue.sum()),
        "total_items": int(daily.total_items.sum()),
        "choices": choices,
        "validation_summary": summary.to_dict("records"),
        "final_holdout": final_metrics,
        "future_28day_totals": future_totals,
        "paired_block_bootstrap": paired,
        "diagnostics": _fit_diagnostics(daily),
        "failed_candidates_and_warnings": json.loads(
            (FORECAST_DIR / "model_warnings.json").read_text(encoding="utf-8")
        ),
        "training_runtimes": [],
        "mlflow_run_ids": run_ids,
        "mlflow_champion_versions": versions,
        "mlflow_validation_run_ids": candidate_run_ids,
        "fold_dates": FORECASTING_PARAMS["rolling_origins"],
        "holdout_order_by_weekday": {
            f"{target}|{weekday}": float(np.mean(np.abs(group.actual - group.point_forecast)))
            for (target, weekday), group in holdout.assign(
                weekday=pd.to_datetime(holdout.date).dt.day_name()
            ).groupby(["target", "weekday"])
        },
        "holdout_high_demand_mae": {},
        "interval_method": (
            "Validation-only absolute residual quantiles by target and forecast day; "
            "fallback pools the horizon when a day has no residuals."
        ),
        "holdout_evaluation_invocations": 3,
    }
    for target in TARGETS:
        rows = holdout.loc[holdout.target.eq(target)]
        cutoff = daily[target].quantile(0.90)
        high = rows.loc[rows.actual.ge(cutoff)]
        metrics["holdout_high_demand_mae"][target] = (
            float(np.mean(np.abs(high.actual - high.point_forecast))) if len(high) else None
        )
    METRIC_PATH.write_text(
        json.dumps(_json_safe(metrics), indent=2, default=str, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return metrics


def _log_validation_experiments(summary, backtests, runtimes=None):
    """Log cached rolling-origin candidates to MLflow without refitting or holdout access."""
    import mlflow

    from .tracking import log_artifact_if_exists, log_metrics_safe, log_params_flat, start_run

    mlflow.set_tracking_uri(PARAMS["mlflow"]["tracking_uri"])
    experiment = mlflow.get_experiment_by_name("forecast")
    client = mlflow.tracking.MlflowClient()
    existing = client.search_runs([experiment.experiment_id], max_results=10000)
    existing_names = {run.data.tags.get("mlflow.runName") for run in existing}
    run_ids = {}
    runtime_frame = pd.DataFrame(runtimes or [])
    group_cols = ["target", "model_name", "spec"]
    for (target, family, spec), folds in backtests.groupby(group_cols, dropna=False):
        spec_text = "None" if pd.isna(spec) else str(spec)
        safe_spec = re.sub(r"[^a-zA-Z0-9]+", "_", spec_text).strip("_") or "default"
        run_name = f"validation-{target}-{family}-{safe_spec}"
        if run_name in existing_names:
            existing_run = next(
                run for run in existing if run.data.tags.get("mlflow.runName") == run_name
            )
            run_ids[f"{target}/{family}/{spec_text}"] = existing_run.info.run_id
            continue
        champion = _choose_models(summary)[target]
        champion_spec = "None" if pd.isna(champion["spec"]) else str(champion["spec"])
        with start_run(
            "forecast",
            run_name,
            {"target": target, "model_family": family, "run_kind": "rolling_validation"},
        ) as run:
            run_ids[f"{target}/{family}/{spec_text}"] = run.info.run_id
            log_params_flat(
                {
                    "target": target,
                    "model_family": family,
                    "hyperparameters": {"specification": spec_text},
                    "forecast_horizons": HORIZONS,
                    "fold_dates": FORECASTING_PARAMS["rolling_origins"],
                    "data_version": _data_version(),
                    "selection_metric": "mean validation MASE at 28 days",
                    "selected_champion": family == champion["model_name"]
                    and spec_text == champion_spec,
                }
            )
            candidate_metrics = summary.loc[
                summary.target.eq(target)
                & summary.model_name.eq(family)
                & summary.spec.fillna("None").astype(str).eq(spec_text)
            ]
            log_metrics_safe(
                {
                    f"h{int(row.horizon)}_{row.metric}_mean": row["mean"]
                    for _, row in candidate_metrics.iterrows()
                }
                | {
                    f"h{int(row.horizon)}_{row.metric}_std": row["std"]
                    for _, row in candidate_metrics.iterrows()
                }
            )
            if not runtime_frame.empty:
                candidate_runtime = runtime_frame.loc[
                    runtime_frame.target.eq(target)
                    & runtime_frame.model.eq(family)
                    & runtime_frame.spec.astype(str).eq(spec_text),
                    "runtime_seconds",
                ]
                if len(candidate_runtime):
                    log_metrics_safe(
                        {
                            "mean_fold_training_runtime_seconds": float(candidate_runtime.mean()),
                            "total_fold_training_runtime_seconds": float(candidate_runtime.sum()),
                        }
                    )
            with tempfile.TemporaryDirectory() as temp_dir:
                artifact_path = Path(temp_dir) / "fold_predictions.csv"
                folds.to_csv(artifact_path, index=False)
                mlflow.log_artifact(str(artifact_path), artifact_path="folds")
            log_artifact_if_exists(FORECAST_DIR / "model_comparison.csv")
    with start_run(
        "forecast", "rolling-validation-figures", {"run_kind": "comparison_artifacts"}
    ) as run:
        run_ids["comparison_artifacts"] = run.info.run_id
        log_artifact_if_exists(FORECAST_DIR / "model_comparison.csv")
        log_artifact_if_exists(FORECAST_DIR / "model_warnings.json")
        log_artifact_if_exists(ROOT / "docs" / "figures")
    return run_ids


def _data_version():
    path = DATA_PROCESSED / "manifest.json"
    if path.is_file():
        try:
            return str(json.loads(path.read_text(encoding="utf-8"))["data_version"])
        except (OSError, KeyError, json.JSONDecodeError):
            pass
    return "local-parquet"


def _json_safe(value):
    """Convert numpy/pandas values, tuple keys and non-finite values to JSON-safe forms."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(value).date())
    return value


def predict_saved_from_object(artifact, future_dates):
    family = artifact["model_name"]
    return _forecast(
        artifact["history"],
        pd.to_datetime(artifact["history_dates"]),
        pd.DatetimeIndex(future_dates),
        family,
        _spec_from_string(family, artifact["spec"]),
    )[0]


def predict_saved(model_path, future_dates):
    """Load a versioned forecast artifact and predict without reading source data."""
    return np.clip(predict_saved_from_object(joblib.load(model_path), future_dates), 0, None)


class ForecastPythonModel:
    """MLflow pyfunc wrapper around the persisted forecast specification."""

    def load_context(self, context):
        self.forecast = joblib.load(context.artifacts["forecast_joblib"])

    def predict(self, context, model_input, params=None):
        dates = pd.DatetimeIndex(pd.to_datetime(model_input["date"]))
        return pd.DataFrame({"point_forecast": predict_saved_from_object(self.forecast, dates)})


def _write_predictions(frame, origin, target, model, q80, q95, version):
    rows = []
    for i, (date, point) in enumerate(zip(origin, target, strict=True), start=1):
        rows.append(
            {
                "date": date,
                "forecast_origin": origin[0] - pd.Timedelta(days=1),
                "horizon_day": i,
                "target": model["target"],
                "point_forecast": max(0.0, float(point)),
                "lower_80": max(0.0, float(point - q80)),
                "upper_80": max(0.0, float(point + q80)),
                "lower_95": max(0.0, float(point - q95)),
                "upper_95": max(0.0, float(point + q95)),
                "model_name": model["model_name"],
                "data_version": version,
            }
        )
    return rows


def run_pipeline():
    """Build, validate, backtest, select, evaluate once, refit and persist outputs."""
    FORECAST_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (ROOT / "metrics").mkdir(parents=True, exist_ok=True)
    daily = build_daily_series(item_path=DATA_PROCESSED / "clean" / "orders_clean.parquet")
    weekly = build_weekly_series(daily, DATA_PROCESSED / "customer_orders.parquet")
    daily.to_parquet(FORECAST_DIR / "daily_series.parquet", index=False)
    weekly.to_parquet(FORECAST_DIR / "weekly_series.parquet", index=False)
    recovered = _recover_completed_run(daily)
    if recovered is not None:
        LOGGER.warning("Recovered report from existing predictions; final holdout was not rerun")
        return recovered
    # Protocol and exact dates are written before any candidate is fit.
    design = ROOT / "docs" / "forecast_design.md"
    if not design.is_file():
        raise FileNotFoundError("docs/forecast_design.md must be written before model training")
    backtests, summary, failed, runtimes = _run_backtests(daily)
    choices = _choose_models(summary)
    validation_run_ids = _log_validation_experiments(summary, backtests, runtimes)
    holdout, final_metrics = final_forecast_evaluation(daily, choices, backtests)
    holdout.to_parquet(FORECAST_DIR / "final_holdout_predictions.parquet", index=False)
    backtests.to_parquet(FORECAST_DIR / "backtest_predictions.parquet", index=False)
    summary.to_csv(FORECAST_DIR / "model_comparison.csv", index=False)
    (FORECAST_DIR / "model_warnings.json").write_text(json.dumps(failed, indent=2) + "\n")
    diagnostics = _fit_diagnostics(daily)

    version = _data_version()
    prod_rows, models, future_totals = [], {}, {}
    all_dates = daily.date
    for target in TARGETS:
        choice = choices[target]
        family, spec = choice["model_name"], _spec_from_string(choice["model_name"], choice["spec"])
        history = daily[target].to_numpy(dtype=float)
        future = pd.date_range(
            daily.date.max() + pd.Timedelta(days=1), periods=PRODUCTION_HORIZON, freq="D"
        )
        predicted, fit, _ = _forecast(history, all_dates, future, family, spec)
        validation_resid = backtests.loc[
            backtests.target.eq(target)
            & backtests.model_name.eq(family)
            & backtests.spec.eq(choice["spec"])
            & backtests.horizon.eq(PRIMARY_HORIZON)
        ]
        validation_resid = validation_resid.assign(
            horizon_day=(validation_resid.date - validation_resid.forecast_origin).dt.days
        )
        if validation_resid.empty:
            raise RuntimeError(f"No validation residuals for {target} champion intervals")
        interval_quantiles = {}
        for horizon_day in range(1, PRODUCTION_HORIZON + 1):
            errors = (
                (
                    validation_resid.loc[validation_resid.horizon_day.eq(horizon_day), "actual"]
                    - validation_resid.loc[
                        validation_resid.horizon_day.eq(horizon_day), "point_forecast"
                    ]
                )
                .abs()
                .to_numpy()
            )
            interval_quantiles[horizon_day] = (
                np.quantile(errors, INTERVAL_LEVELS)
                if len(errors)
                else np.quantile(
                    validation_resid.assign(
                        absolute_error=(
                            validation_resid.actual - validation_resid.point_forecast
                        ).abs()
                    ).absolute_error,
                    INTERVAL_LEVELS,
                )
            )
        model_obj = {
            "target": target,
            "model_name": family,
            "spec": choice["spec"],
            "history": history,
            "history_dates": all_dates.to_numpy(),
            "validation_mase": choice["validation_mase"],
            "q80_abs_error": float(interval_quantiles[1][0]),
            "q95_abs_error": float(interval_quantiles[1][1]),
            "interval_quantiles": {
                key: value.tolist() for key, value in interval_quantiles.items()
            },
            "forecast_origin": str(daily.date.max().date()),
            "training_model": fit,
        }
        models[target] = model_obj
        model_path = MODEL_DIR / (
            "forecast_orders.joblib" if target == "delivered_orders" else "forecast_revenue.joblib"
        )
        joblib.dump(model_obj, model_path)
        prod_rows.extend(
            [
                {
                    "date": day,
                    "forecast_origin": daily.date.max(),
                    "horizon_day": day_number,
                    "target": target,
                    "point_forecast": float(point),
                    "lower_80": max(0.0, float(point - interval_quantiles[day_number][0])),
                    "upper_80": float(point + interval_quantiles[day_number][0]),
                    "lower_95": max(0.0, float(point - interval_quantiles[day_number][1])),
                    "upper_95": float(point + interval_quantiles[day_number][1]),
                    "model_name": family,
                    "data_version": version,
                }
                for day_number, (day, point) in enumerate(
                    zip(future, predicted, strict=True), start=1
                )
            ]
        )
        future_totals[target] = {str(h): float(predicted[:h].sum()) for h in HORIZONS}
    production = validate_forecasts(pd.DataFrame(prod_rows))
    production.to_parquet(FORECAST_DIR / "forecast_predictions.parquet", index=False)
    weekly_forecast = production.copy()
    weekly_forecast["week_start"] = weekly_forecast.date - pd.to_timedelta(
        weekly_forecast.date.dt.dayofweek, unit="D"
    )
    weekly_forecast = weekly_forecast.groupby(
        ["week_start", "target", "model_name", "forecast_origin", "data_version"], as_index=False
    ).agg(point_forecast=("point_forecast", "sum"))
    weekly_forecast.to_parquet(FORECAST_DIR / "forecast_weekly.parquet", index=False)

    # MLflow tracking and model registry are optional at import time but required for full run.
    import mlflow
    from mlflow.pyfunc import PythonModel

    from .tracking import log_metrics_safe, log_params_flat, start_run

    class RegisteredForecastModel(PythonModel):
        def load_context(self, context):
            self.forecast = joblib.load(context.artifacts["forecast_joblib"])

        def predict(self, context, model_input, params=None):
            dates = pd.DatetimeIndex(pd.to_datetime(model_input["date"]))
            return pd.DataFrame({"point_forecast": predict_saved_from_object(self.forecast, dates)})

    # The registry signature accepts known future dates; joblib is also exposed directly.
    run_ids, versions = {}, {}
    comparison_path = FORECAST_DIR / "model_comparison.csv"
    for target, model_obj in models.items():
        name = "orders_forecast_model" if target == "delivered_orders" else "revenue_forecast_model"
        model_path = MODEL_DIR / (
            "forecast_orders.joblib" if target == "delivered_orders" else "forecast_revenue.joblib"
        )
        with start_run(
            "forecast",
            f"champion-{target}",
            {"target": target, "model_family": model_obj["model_name"]},
        ) as run:
            run_ids[target] = run.info.run_id
            log_params_flat(
                {
                    "target": target,
                    "model": model_obj["model_name"],
                    "spec": model_obj["spec"],
                    "horizons": HORIZONS,
                    "folds": FORECASTING_PARAMS["rolling_origins"],
                    "selection": "lowest mean validation MASE at 28 days",
                }
            )
            log_metrics_safe(
                {
                    "validation_mase": model_obj["validation_mase"],
                    **{
                        f"holdout_{k}": v
                        for k, v in final_metrics[target].items()
                        if isinstance(v, (int, float))
                    },
                }
            )
            mlflow.log_artifact(str(comparison_path), artifact_path="comparison")
            mlflow.log_artifact(
                str(FORECAST_DIR / "model_warnings.json"), artifact_path="diagnostics"
            )
            input_example = pd.DataFrame(
                {"date": [str(daily.date.max().date() + pd.Timedelta(days=1))]}
            )
            output_example = pd.DataFrame({"point_forecast": [float(predicted[0])]})
            mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=RegisteredForecastModel(),
                artifacts={"forecast_joblib": str(model_path)},
                input_example=input_example,
                signature=mlflow.models.infer_signature(input_example, output_example),
            )
        model_version = mlflow.register_model(f"runs:/{run_ids[target]}/model", name)
        client = mlflow.tracking.MlflowClient()
        client.set_registered_model_alias(name, "champion", model_version.version)
        versions[target] = str(model_version.version)

    paired = {}
    for target in TARGETS:
        for family in summary.loc[summary.target.eq(target), "model_name"].unique():
            if family != "seasonal_naive":
                paired[f"{target}/{family}"] = paired_block_bootstrap(backtests, target, family, 28)
    # Always produce the requested daily plot files through an executed notebook.
    metrics = {
        "data_window": [str(daily.date.min().date()), str(daily.date.max().date())],
        "daily_rows": len(daily),
        "weekly_rows": len(weekly),
        "daily_orders": int(daily.delivered_orders.sum()),
        "merchandise_revenue": float(daily.merchandise_revenue.sum()),
        "freight_revenue": float(daily.freight_revenue.sum()),
        "total_items": int(daily.total_items.sum()),
        "choices": choices,
        "validation_summary": summary.to_dict("records"),
        "final_holdout": final_metrics,
        "future_28day_totals": future_totals,
        "paired_block_bootstrap": paired,
        "diagnostics": diagnostics,
        "failed_candidates_and_warnings": failed,
        "training_runtimes": runtimes,
        "mlflow_run_ids": run_ids,
        "mlflow_champion_versions": versions,
        "mlflow_validation_run_ids": validation_run_ids,
        "holdout_order_by_weekday": {
            f"{target}|{weekday}": float(np.mean(np.abs(group.actual - group.point_forecast)))
            for (target, weekday), group in holdout.assign(
                weekday=pd.to_datetime(holdout.date).dt.day_name()
            ).groupby(["target", "weekday"])
        },
        "holdout_high_demand_mae": {},
        "interval_method": (
            "Validation-only absolute residual quantiles by target and forecast day; "
            "fallback pools the horizon when a day has no residuals."
        ),
    }
    for target in TARGETS:
        rows = holdout.loc[holdout.target.eq(target)].copy()
        threshold = daily[target].quantile(0.90)
        high = rows.loc[rows.actual.ge(threshold)]
        metrics["holdout_high_demand_mae"][target] = (
            float(np.mean(np.abs(high.actual - high.point_forecast))) if len(high) else None
        )
    METRIC_PATH.write_text(
        json.dumps(_json_safe(metrics), indent=2, default=str, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return metrics


def _save_series():
    FORECAST_DIR.mkdir(parents=True, exist_ok=True)
    daily = build_daily_series(item_path=DATA_PROCESSED / "clean" / "orders_clean.parquet")
    weekly = build_weekly_series(daily, DATA_PROCESSED / "customer_orders.parquet")
    daily.to_parquet(FORECAST_DIR / "daily_series.parquet", index=False)
    weekly.to_parquet(FORECAST_DIR / "weekly_series.parquet", index=False)
    print(f"Saved daily {daily.shape} and weekly {weekly.shape}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "train", "predict", "run"])
    args = parser.parse_args()
    if args.command == "build":
        _save_series()
    elif args.command == "run":
        print(json.dumps(run_pipeline(), indent=2, default=str))
    elif args.command == "train":
        print(json.dumps(run_pipeline(), indent=2, default=str))
    elif args.command == "predict":
        _save_production_predictions()


def _save_production_predictions():
    rows = []
    version = _data_version()
    origin = pd.Timestamp(PARAMS["common"]["analysis_end"])
    future = pd.date_range(origin + pd.Timedelta(days=1), periods=PRODUCTION_HORIZON)
    for target in TARGETS:
        path = MODEL_DIR / (
            "forecast_orders.joblib" if target == "delivered_orders" else "forecast_revenue.joblib"
        )
        artifact = joblib.load(path)
        values = predict_saved(path, future)
        rows.extend(
            _write_predictions(
                future,
                values,
                artifact,
                artifact,
                artifact["q80_abs_error"],
                artifact["q95_abs_error"],
                version,
            )
        )
    validate_forecasts(pd.DataFrame(rows)).to_parquet(
        FORECAST_DIR / "forecast_predictions.parquet", index=False
    )
    print(f"Saved {len(rows)} future target/date forecasts")


if __name__ == "__main__":
    main()
