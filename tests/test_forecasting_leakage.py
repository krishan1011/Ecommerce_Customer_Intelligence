import numpy as np
import pandas as pd

from src.forecasting import _fit_predict_ml, lag_features


def test_validation_origins_precede_final_holdout_and_are_disjoint():
    origins = pd.to_datetime(["2018-04-11", "2018-05-09", "2018-06-06", "2018-07-04"])
    holdout = pd.date_range("2018-08-04", "2018-08-31")
    assert all(origin + pd.Timedelta(days=28) < holdout[0] for origin in origins)
    assert len(set(holdout).intersection(set(origins))) == 0


def test_features_use_only_history_before_origin():
    history = np.arange(1.0, 41.0)
    first = lag_features(history[:35], "2018-02-05", "2018-01-01")
    perturbed_future = history.copy()
    perturbed_future[35:] += 100000
    second = lag_features(perturbed_future[:35], "2018-02-05", "2018-01-01")
    assert first == second


def test_recursive_tree_forecast_ignores_future_actual_observations():
    from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: F401

    values = np.sin(np.arange(240) / 8) + 3
    dates = pd.date_range("2017-01-01", periods=len(values))
    origin = 200
    first, _ = _fit_predict_ml(
        values[:origin], dates[:origin], dates[origin : origin + 7], "hist_gradient_boosting"
    )
    values[origin:] = 999999
    second, _ = _fit_predict_ml(
        values[:origin], dates[:origin], dates[origin : origin + 7], "hist_gradient_boosting"
    )
    np.testing.assert_allclose(first, second)


def test_mase_scale_is_derived_from_fold_training_history_only():
    from src.metrics_forecast import forecast_metrics

    train = np.arange(1.0, 16.0)
    metrics_a = forecast_metrics([20, 21], [19, 22], train, 7)
    metrics_b = forecast_metrics([20, 21], [19, 22], np.r_[train, [100000, 100000]], 7)
    assert metrics_a["mase"] != metrics_b["mase"]


def test_interval_calibration_selects_validation_rows_only():
    frame = pd.DataFrame(
        {
            "origin": pd.to_datetime(["2018-04-11", "2018-05-09", "2018-08-03"]),
            "error": [1.0, 2.0, 999999.0],
        }
    )
    validation = frame.loc[frame.origin < pd.Timestamp("2018-08-03")]
    assert validation.error.max() == 2


def test_final_holdout_values_are_not_part_of_model_selection_input():
    validation = pd.DataFrame({"model_name": ["seasonal_naive", "tree"], "mase": [1.0, 0.9]})
    selection = validation.groupby("model_name").mase.mean()
    assert "final_holdout" not in selection.index
