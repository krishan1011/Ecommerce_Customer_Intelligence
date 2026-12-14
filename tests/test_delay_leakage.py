import pandas as pd
import pytest

from src.delay_features import PREDICTOR_ALLOWLIST, _asof_event_features


def test_predictor_allowlist_excludes_identifiers_and_outcomes():
    forbidden = {
        "order_id",
        "customer_unique_id",
        "seller_id",
        "product_id",
        "label_late",
        "delivered_customer_ts",
        "delivered_carrier_ts",
        "is_late",
        "is_delivered",
        "order_status",
        "review_score",
        "shipping_limit_ts",
        "approved_ts",
    }
    assert not forbidden.intersection(PREDICTOR_ALLOWLIST)


def test_future_delivery_events_cannot_change_earlier_features():
    query = pd.DataFrame({"seller": ["s"], "purchase_ts": pd.to_datetime(["2018-03-01"])})
    base = pd.DataFrame(
        {
            "seller": ["s"],
            "available_ts": pd.to_datetime(["2018-02-28"]),
            "late": [1.0],
            "delivery_days": [10.0],
            "delay_days": [2.0],
        }
    )
    future = pd.concat(
        [
            base,
            pd.DataFrame(
                {
                    "seller": ["s"],
                    "available_ts": pd.to_datetime(["2018-03-02"]),
                    "late": [0.0],
                    "delivery_days": [4.0],
                    "delay_days": [-1.0],
                }
            ),
        ],
        ignore_index=True,
    )
    before = _asof_event_features(query, base, "seller")
    after = _asof_event_features(query, future, "seller")
    pd.testing.assert_frame_equal(before, after)


def test_current_outcome_perturbation_is_not_a_predictor():
    assert "label_late" not in PREDICTOR_ALLOWLIST
    assert "delivered_customer_ts" not in PREDICTOR_ALLOWLIST


def test_all_historical_events_are_strictly_before_prediction_time():
    query = pd.DataFrame(
        {"seller": ["s", "s"], "purchase_ts": pd.to_datetime(["2018-03-01", "2018-03-02"])}
    )
    events = pd.DataFrame(
        {
            "seller": ["s", "s", "s"],
            "available_ts": pd.to_datetime(["2018-02-28", "2018-03-01", "2018-03-02"]),
            "late": [0.0, 1.0, 1.0],
            "delivery_days": [2.0, 3.0, 4.0],
            "delay_days": [-1.0, 1.0, 2.0],
        }
    )
    features = _asof_event_features(query, events, "seller")
    assert features.loc[0, "prior_count"] == 1
    assert features.loc[1, "prior_count"] == 2
    assert features.loc[1, "latest_outcome_ts"] < query.loc[1, "purchase_ts"]


def test_train_only_preprocessing_does_not_change_validation_schema():
    sklearn = pytest.importorskip("sklearn")
    from src.delay import _preprocessor

    train = pd.DataFrame({"n_items": [1.0, 2.0], "primary_category": ["a", "b"]})
    validation = pd.DataFrame({"n_items": [100.0], "primary_category": ["future-category"]})
    prep = _preprocessor(list(train.columns), scale=False)
    fit = prep.fit_transform(train)
    transformed = prep.transform(validation)
    assert transformed.shape[1] == fit.shape[1]
    assert sklearn.__version__
