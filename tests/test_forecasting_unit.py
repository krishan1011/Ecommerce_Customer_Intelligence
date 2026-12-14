import numpy as np
import pandas as pd
import pytest

from src.forecasting import (
    build_daily_series,
    build_weekly_series,
    lag_features,
    moving_average_forecast,
    naive_forecast,
    seasonal_naive_forecast,
    validate_forecasts,
)
from src.metrics_forecast import forecast_metrics


def test_daily_aggregation_does_not_duplicate_order_revenue(tmp_path):
    frame = pd.DataFrame(
        {
            "order_id": ["a", "a", "b"],
            "customer_unique_id": ["x", "x", "y"],
            "purchase_ts": ["2017-01-01", "2017-01-01", "2017-01-03"],
            "order_status": ["delivered"] * 3,
            "price": [10.0, 5.0, 4.0],
            "freight_value": [2.0, 1.0, 3.0],
        }
    )
    path = tmp_path / "orders.parquet"
    frame.to_parquet(path)
    params = {
        "common": {
            "analysis_start": "2017-01-01",
            "analysis_end": "2017-01-03",
            "valid_statuses": ["delivered"],
        }
    }
    daily = build_daily_series(path, params)
    assert daily.delivered_orders.sum() == 2
    assert daily.merchandise_revenue.sum() == 19
    assert daily.freight_revenue.sum() == 6
    assert daily.total_items.sum() == 3


def test_continuous_daily_and_weekly_aggregates_reconcile():
    daily = pd.DataFrame(
        {
            "date": pd.date_range("2018-08-27", periods=5),
            "delivered_orders": [1, 0, 2, 0, 1],
            "unique_customers": [1, 0, 2, 0, 1],
            "merchandise_revenue": [10.0, 0, 25, 0, 5],
            "freight_revenue": [2.0, 0, 4, 0, 1],
            "average_order_value": [10.0, np.nan, 12.5, np.nan, 5.0],
            "total_items": [1, 0, 3, 0, 1],
            "source_observed": [True] * 5,
        }
    )
    weekly = build_weekly_series(daily)
    assert weekly.delivered_orders.sum() == daily.delivered_orders.sum()
    assert weekly.merchandise_revenue.sum() == daily.merchandise_revenue.sum()


def test_baselines_are_genuine_multi_step():
    history = np.arange(1, 15)
    assert naive_forecast(history, 3).tolist() == [14, 14, 14]
    assert seasonal_naive_forecast(history, 9).tolist() == [8, 9, 10, 11, 12, 13, 14, 8, 9]
    assert moving_average_forecast(history, 2, 7).tolist() == [11.0, 11.0]


def test_hand_calculated_forecast_metrics_and_zero_denominators():
    actual, predicted = np.array([2.0, 4.0]), np.array([1.0, 5.0])
    metrics = forecast_metrics(actual, predicted, np.arange(1.0, 10.0), seasonal_period=7)
    assert metrics["mae"] == 1
    assert metrics["rmse"] == 1
    assert metrics["wape"] == pytest.approx(2 / 6)
    assert metrics["smape"] == pytest.approx((2 / 3 + 2 / 9) / 2)
    assert metrics["mase"] == pytest.approx(1 / 7)
    zero = forecast_metrics([0, 0], [0, 1], np.ones(8), seasonal_period=7)
    assert zero["wape"] is None
    assert zero["percentage_aggregate_error"] is None
    assert zero["mase"] is None
    assert zero["mase_unavailable_reason"]


def test_lags_and_rolling_features_exclude_forecast_day():
    features = lag_features(np.arange(1.0, 29.0), "2018-02-01", "2018-01-01")
    assert features["lag_1"] == 28
    assert features["lag_7"] == 22
    assert features["rolling_mean_7"] == 25
    assert features["rolling_mean_28"] == 14.5
    assert features["rolling_min_7"] == 22
    assert features["rolling_max_7"] == 28


def test_prediction_intervals_are_ordered_and_nonnegative():
    frame = pd.DataFrame(
        [
            {
                "date": pd.Timestamp("2018-09-01"),
                "forecast_origin": pd.Timestamp("2018-08-31"),
                "horizon_day": 1,
                "target": "delivered_orders",
                "point_forecast": 3.0,
                "lower_80": 2.0,
                "upper_80": 4.0,
                "lower_95": 1.0,
                "upper_95": 5.0,
                "model_name": "seasonal_naive",
                "data_version": "test",
            }
        ]
    )
    assert len(validate_forecasts(frame)) == 1
