import pandas as pd
import pytest

from src.config import DATA_PROCESSED, ROOT
from src.forecasting import validate_daily, validate_forecasts, validate_weekly


def test_saved_forecasting_artifacts_validate_when_available():
    directory = DATA_PROCESSED / "forecasting"
    daily_path = directory / "daily_series.parquet"
    weekly_path = directory / "weekly_series.parquet"
    forecast_path = directory / "forecast_predictions.parquet"
    if not all(path.is_file() for path in (daily_path, weekly_path, forecast_path)):
        pytest.skip("Local DVC forecasting outputs are absent")
    daily = validate_daily(pd.read_parquet(daily_path))
    weekly = validate_weekly(pd.read_parquet(weekly_path))
    forecasts = validate_forecasts(pd.read_parquet(forecast_path))
    assert daily.date.is_monotonic_increasing
    assert weekly.delivered_orders.sum() == daily.delivered_orders.sum()
    assert set(forecasts.target) == {"delivered_orders", "merchandise_revenue"}
    assert not forecasts.duplicated(["forecast_origin", "target", "date"]).any()


def test_saved_forecast_model_loads_and_predicts_without_database():
    import joblib

    from src.forecasting import predict_saved

    path = ROOT / "models" / "forecast_orders.joblib"
    if not path.is_file():
        pytest.skip("Local DVC model artifact is absent")
    artifact = joblib.load(path)
    dates = pd.date_range(
        pd.Timestamp(artifact["forecast_origin"]) + pd.Timedelta(days=1), periods=3
    )
    values = predict_saved(path, dates)
    assert len(values) == 3
    assert (values >= 0).all()
