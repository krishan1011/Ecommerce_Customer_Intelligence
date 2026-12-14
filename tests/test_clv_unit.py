import numpy as np
import pandas as pd

from src.clv import (
    actual_repeat_counts,
    empirical_bayes_shrinkage,
    monthly_discounted_value,
    summary_data,
    value_deciles,
)


def _orders():
    return pd.DataFrame(
        {
            "customer_unique_id": ["a", "a", "a", "b", "c"],
            "order_id": ["a1", "a2", "a3", "b1", "c1"],
            "purchase_ts": pd.to_datetime(
                ["2020-01-01", "2020-01-11", "2020-02-01", "2020-01-03", "2020-02-01"]
            ),
            "item_revenue": [10.0, 20.0, 30.0, 50.0, 40.0],
        }
    )


def test_summary_data_is_cutoff_safe_and_uses_repeat_order_item_revenue():
    orders = _orders()
    expected = summary_data(orders, ["a", "b", "c"], "2020-02-02")
    altered = pd.concat(
        [
            orders,
            pd.DataFrame(
                {
                    "customer_unique_id": ["a"],
                    "order_id": ["future"],
                    "purchase_ts": [pd.Timestamp("2020-02-02")],
                    "item_revenue": [9999.0],
                }
            ),
        ],
        ignore_index=True,
    )
    actual = summary_data(altered, ["a", "b", "c"], "2020-02-02")
    pd.testing.assert_frame_equal(expected, actual)
    assert expected.loc[0, "frequency"] == 2
    assert expected.loc[0, "monetary_value"] == 25.0
    assert expected.loc[1, "frequency"] == 0
    assert expected.loc[1, "monetary_value"] == 0.0


def test_actual_repeat_counts_counts_only_open_horizon():
    actual = actual_repeat_counts(_orders(), ["a", "b"], "2020-01-10", 23)
    np.testing.assert_array_equal(actual, [2, 0])


def test_empirical_bayes_shrinkage_returns_global_prior_for_one_timers():
    orders = pd.concat(
        [
            _orders(),
            pd.DataFrame(
                {
                    "customer_unique_id": ["d", "d"],
                    "order_id": ["d1", "d2"],
                    "purchase_ts": pd.to_datetime(["2020-01-02", "2020-01-12"]),
                    "item_revenue": [10.0, 15.0],
                }
            ),
        ],
        ignore_index=True,
    )
    summary = summary_data(orders, ["a", "b", "c", "d"], "2020-02-02")
    result = empirical_bayes_shrinkage(orders, summary)
    assert result["means"].get("b", result["global_repeat_mean"]) == result["global_repeat_mean"]
    assert 0 <= result["weights"]["a"] <= 1
    assert result["weights"]["d"] <= result["weights"]["a"]


def test_monthly_discounted_value_and_deciles():
    assert monthly_discounted_value([1, 1], [100], 0.2, 0.0) == 40.0
    assert (
        value_deciles(np.arange(1, 101)).tolist()
        == [1] * 10
        + [2] * 10
        + [3] * 10
        + [4] * 10
        + [5] * 10
        + [6] * 10
        + [7] * 10
        + [8] * 10
        + [9] * 10
        + [10] * 10
    )


def test_bgnbd_fit_has_finite_predictions_when_lifetimes_is_available():
    import pytest

    pytest.importorskip("lifetimes")
    from src.clv import _expected_orders, fit_bgnbd

    summary = pd.DataFrame(
        {
            "frequency": [0, 0, 1, 1, 2, 3, 0, 1],
            "recency": [0, 0, 15, 25, 30, 60, 0, 70],
            "T": [90, 120, 90, 100, 110, 120, 80, 100],
        }
    )
    model = fit_bgnbd(summary, 0.1)
    prediction = _expected_orders(model, summary, 90)
    assert np.isfinite(prediction).all()
    assert (prediction >= 0).all()


def test_bgnbd_recovers_approximate_simulated_parameters():
    import pytest

    generated = pytest.importorskip("lifetimes.generate_data")
    from src.clv import fit_bgnbd

    np.random.seed(41)
    simulated = generated.beta_geometric_nbd_model(T=10, r=0.8, alpha=10, a=2, b=3, size=3000)[
        ["frequency", "recency", "T"]
    ]
    simulated["recency"] *= 30.4375
    simulated["T"] *= 30.4375
    fitted = fit_bgnbd(simulated, penalizer=0.0001)
    assert fitted.r == pytest.approx(0.8, rel=0.5)
    assert fitted.alpha == pytest.approx(10, rel=0.5)
    assert fitted.a == pytest.approx(2, rel=0.5)
    assert fitted.b == pytest.approx(3, rel=0.5)
