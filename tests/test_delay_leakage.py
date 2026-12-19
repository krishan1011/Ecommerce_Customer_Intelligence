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


def test_distinct_pairs_use_their_own_prior_and_ignore_future_changes():
    from src.delay_features import _attach_historical_features

    orders = pd.DataFrame(
        {
            "order_id": list("abcd"),
            "purchase_ts": pd.to_datetime(["2018-01-01", "2018-01-10", "2018-02-05", "2018-04-01"]),
            "delivered_customer_ts": pd.to_datetime(
                ["2018-01-06", "2018-01-15", "2018-02-06", "2018-04-03"]
            ),
            "label_late": [1, 0, 0, 1],
        }
    )
    orders["estimated_delivery_ts"] = orders.purchase_ts + pd.to_timedelta([3, 7, 7, 1], unit="D")
    items = orders.loc[[0, 0, 1, 2, 2, 3], ["order_id", "purchase_ts"]].reset_index(drop=True)
    items["seller_id"] = ["s", "s", "new", "s", "new", "s"]
    items["customer_state"] = "SP"
    items["seller_state"] = "RJ"
    # Reordering places a future order in the gap left by deduplication.
    items = items.iloc[[0, 1, 5, 2, 3, 4]].reset_index(drop=True)
    baseline = _attach_historical_features(orders, items)
    assert baseline.loc[1, "seller_historical_late_rate"] == 1
    assert baseline.loc[2, "seller_prior_order_count"] == 2
    assert baseline.loc[2, "seller_completed_order_count"] == 2
    assert baseline.loc[2, "route_prior_order_count"] == 2
    assert baseline.loc[2, "route_prior_completed_orders"] == 2
    assert baseline.loc[2, "seller_completed_orders_last_30d"] == 2
    assert baseline.loc[2, "route_average_delay_days"] == 0
    assert baseline.loc[2, "seller_max_historical_late_rate"] > 0.5
    perturbed = orders.copy()
    perturbed.loc[2, "label_late"] = 1
    perturbed.loc[2, "delivered_customer_ts"] = pd.Timestamp("2018-03-03")
    altered = _attach_historical_features(perturbed.iloc[:3], items.loc[items.order_id != "d"])
    history = baseline.columns.difference(orders.columns)
    pd.testing.assert_frame_equal(baseline.loc[:2, history], altered[history])


def test_rolling_event_units_and_boundaries():
    query = pd.DataFrame({"s": [1], "purchase_ts": pd.to_datetime(["2018-05-01"])})
    events = pd.DataFrame(
        {
            "s": [1] * 4,
            "available_ts": pd.to_datetime(
                ["2018-01-31", "2018-03-31", "2018-04-01", "2018-05-01"]
            ).as_unit("us"),
            "late": [0, 1, 1, 1],
            "delivery_days": [1] * 4,
            "delay_days": [0] * 4,
        }
    )
    query["purchase_ts"] = query.purchase_ts.dt.as_unit("ns")
    row = _asof_event_features(query, events, "s").iloc[0]
    assert row.last30_count == 1
    assert row.last90_count == 3
    assert row.prior_count == 3
