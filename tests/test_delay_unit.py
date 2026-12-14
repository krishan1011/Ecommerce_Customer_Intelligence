import numpy as np
import pandas as pd

from src.delay_features import _asof_event_features, _base_order_table
from src.metrics_delay import assign_bands, metrics_at_k, select_profit_policy


def test_order_aggregation_keeps_price_and_freight_separate():
    items = pd.DataFrame(
        {
            "order_id": ["o1", "o1"],
            "order_item_id": [1, 2],
            "customer_unique_id": ["c", "c"],
            "product_id": ["p1", "p2"],
            "seller_id": ["s1", "s2"],
            "customer_state": ["SP", "SP"],
            "seller_state": ["SP", "RJ"],
            "category_en": ["a", "b"],
            "price": [10.0, 5.0],
            "freight_value": [2.0, 3.0],
            "order_status": ["delivered", "delivered"],
            "purchase_ts": pd.to_datetime(["2018-01-01"] * 2),
            "estimated_delivery_ts": pd.to_datetime(["2018-01-03"] * 2),
            "delivered_customer_ts": pd.to_datetime(["2018-01-04"] * 2),
        }
    )
    products = pd.DataFrame(
        {
            "product_id": ["p1", "p2"],
            "category_en": ["a", "b"],
            "weight_g": [1.0, 2.0],
            "volume_cm3": [3.0, 4.0],
            "photos_qty": [1, 2],
            "description_length": [20, 30],
        }
    )
    geo = pd.DataFrame(
        {
            "order_id": ["o1"],
            "customer_lat": [-23.5],
            "customer_lng": [-46.6],
            "seller_lat": [-23.5],
            "seller_lng": [-46.6],
        }
    )
    row = _base_order_table(items, products, geo).iloc[0]
    assert row.n_items == 2
    assert row.item_revenue == 15
    assert row.freight_total == 5
    assert row.n_distinct_sellers == 2
    assert row.multi_seller_order


def test_strict_asof_excludes_current_and_tied_delivery_events():
    query = pd.DataFrame(
        {"seller": ["s", "s"], "purchase_ts": pd.to_datetime(["2018-01-02", "2018-01-03"])},
        index=[10, 11],
    )
    events = pd.DataFrame(
        {
            "seller": ["s", "s"],
            "available_ts": pd.to_datetime(["2018-01-02T00:00:00", "2018-01-02T12:00:00"]),
            "late": [1, 0],
            "delivery_days": [2.0, 3.0],
            "delay_days": [1.0, -1.0],
        }
    )
    result = _asof_event_features(query, events, "seller")
    assert result.loc[10, "prior_count"] == 0
    assert result.loc[11, "prior_count"] == 2
    assert result.loc[11, "prior_late_count"] == 1


def test_operating_policies_and_bands():
    y = np.array([0, 1, 1, 0, 1])
    p = np.array([0.1, 0.9, 0.8, 0.2, 0.7])
    top = metrics_at_k(y, p, shares=(0.4,))["40%"]
    assert top["late_captured"] == 2
    policy = select_profit_policy(y, p, 0.1, 30, 0.5, 0.4)
    assert policy["flagged"] <= 2
    assert policy["expected_value_brl"] > 0
    assert assign_bands(p, 0.2, 0.8).tolist() == ["low", "high", "high", "medium", "medium"]
