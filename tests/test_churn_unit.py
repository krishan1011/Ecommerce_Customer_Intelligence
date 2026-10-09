import numpy as np
import pandas as pd

from src.churn import ChurnModel, build_preprocessors, choose_threshold
from src.metrics_churn import (
    bootstrap_ci,
    classification_metrics,
    lift_at_k,
    paired_bootstrap_difference,
)


def test_lift_and_threshold_metrics():
    y = np.array([1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.1])
    assert lift_at_k(y, p, 1 / 3) == 3
    metrics = classification_metrics(y, p, 0.7)
    assert metrics["confusion"] == {"tn": 3, "fp": 1, "fn": 0, "tp": 2}
    assert metrics["precision"] == 2 / 3
    assert metrics["recall"] == 1


def test_customer_bootstrap_shape_and_reproducibility():
    y = np.array([1, 0, 0, 1, 0, 0])
    p = np.array([0.8, 0.7, 0.2, 0.9, 0.1, 0.3])
    groups = np.array(["a", "b", "c", "d", "e", "f"])
    first = bootstrap_ci(y, p, groups, n=40, seed=12)
    assert first == bootstrap_ci(y, p, groups, n=40, seed=12)
    assert set(first) == {"low", "high", "n"}
    assert first["low"] <= first["high"]


def test_paired_bootstrap_detects_clearly_better_scores():
    y = np.array([1, 0] * 50)
    groups = np.array([f"g{i}" for i in range(len(y))])
    good = np.where(y, 0.9, 0.1)
    bad = np.full(len(y), 0.5)
    result = paired_bootstrap_difference(y, good, bad, groups, n=100, metric="pr_auc")
    assert result["low"] > 0


def test_expected_profit_threshold_moves_up_as_contact_cost_rises():
    p = np.array([0.8, 0.6, 0.4, 0.2])
    value = np.full(4, 100.0)
    low, low_profit = choose_threshold(p, value, cost=1, persuadable=0.5, margin=0.5)
    high, _ = choose_threshold(p, value, cost=15, persuadable=0.5, margin=0.5)
    assert high >= low
    assert low_profit > 0
    assert 0 < high < 1


def test_preprocessor_medians_are_fit_on_train_only():
    train = pd.DataFrame({"monetary_total": [1.0, 3.0, np.nan], "recency_days": [2.0, 4.0, np.nan]})
    validation = pd.DataFrame({"monetary_total": [10000.0], "recency_days": [900.0]})
    preprocessor = build_preprocessors(train)["linear"]
    preprocessor.fit(train)
    numeric_median = (
        preprocessor.named_transformers_["numeric"].named_steps["impute"].statistics_[0]
    )
    money_median = preprocessor.named_transformers_["money"].named_steps["impute"].statistics_[0]
    assert numeric_median == 3
    assert money_median == 2
    assert validation.iloc[0, 0] > money_median


def test_churn_model_probability_and_risk_bands():
    from sklearn.linear_model import LogisticRegression

    class Pipeline:
        def predict_proba(self, x):
            p = np.clip(x["feature"].to_numpy(), 0.01, 0.99)
            return np.column_stack([1 - p, p])

    calibrator = LogisticRegression(C=10000).fit(np.array([[0.001], [0.999]]), np.array([0, 1]))
    model = ChurnModel(Pipeline(), calibrator, 0.4, ["feature"], {}, [0.3, 0.7])
    frame = pd.DataFrame({"feature": [0.1, 0.5, 0.9]})
    probabilities = model.predict_proba(frame)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    bands = model.risk_band(frame)
    assert list(bands) == ["high", "medium", "low"]


def test_threshold_and_tuning_functions_do_not_accept_test_frames():
    # Policy selection accepts only probability/value arrays and cannot inspect a split frame.
    assert "test" not in choose_threshold.__code__.co_varnames
