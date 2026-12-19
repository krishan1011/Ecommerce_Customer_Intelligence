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


def test_end_to_end_split_maturity_and_invalid_outcomes(tmp_path):
    from src.config import PARAMS
    from src.delay_features import PREDICTOR_ALLOWLIST, make_order_features

    cfg = PARAMS["delay"]
    dates = pd.to_datetime(
        [
            cfg[k]
            for k in [
                "train_end",
                "train_end",
                "validation_start",
                "validation_end",
                "test_start",
                "test_end",
            ]
        ]
    )
    items = pd.DataFrame(
        {
            "order_id": list("abcdef"),
            "order_item_id": 1,
            "customer_unique_id": "c",
            "product_id": "p",
            "seller_id": "s",
            "customer_state": "SP",
            "seller_state": "SP",
            "category_en": "x",
            "price": 2.0,
            "freight_value": 1.0,
            "order_status": PARAMS["common"]["valid_statuses"][0],
            "purchase_ts": dates,
            "estimated_delivery_ts": dates + pd.Timedelta(days=10),
            "delivered_customer_ts": [
                dates[2],
                dates[1] + pd.Timedelta(days=2),
                dates[4],
                dates[3] - pd.Timedelta(days=1),
                pd.NaT,
                pd.Timestamp(cfg["observation_cutoff"]),
            ],
        }
    )
    products = pd.DataFrame(
        {
            "product_id": ["p"],
            "category_en": "x",
            "weight_g": 1.0,
            "volume_cm3": 1.0,
            "photos_qty": 1,
            "description_length": 1,
        }
    )
    geo = pd.DataFrame(
        {
            "order_id": items.order_id,
            "customer_lat": 0.0,
            "customer_lng": 0.0,
            "seller_lat": 1.0,
            "seller_lng": 1.0,
        }
    )
    paths = [tmp_path / f"{i}.parquet" for i in range(3)]
    for frame, path in zip((items, geo, products), paths):
        frame.to_parquet(path, index=False)
    before, metadata = make_order_features(*paths)
    assert before.label_eligible.tolist() == [False, True, False, False, False, True]
    assert metadata["exclusions"]["invalid_actual"] == 1
    assert before.loc[3:4, "label_late"].isna().all()
    items.loc[1, "delivered_customer_ts"] = dates[1] + pd.Timedelta(days=15)
    items.loc[2:, "price"] = 500.0
    items.loc[2, "delivered_customer_ts"] = dates[2] + pd.Timedelta(days=1)
    items.to_parquet(paths[0], index=False)
    after, _ = make_order_features(*paths)
    pd.testing.assert_frame_equal(
        before.loc[:1, PREDICTOR_ALLOWLIST], after.loc[:1, PREDICTOR_ALLOWLIST]
    )


def test_holdout_receipt_blocks_even_after_dvc_cleanup(tmp_path, monkeypatch):
    import pytest

    from src import delay

    monkeypatch.setattr(delay, "OUT", tmp_path)
    monkeypatch.setattr(delay, "TEST_PATH", tmp_path / "missing.parquet")
    assert delay.CHECKPOINT.is_file()
    with pytest.raises(RuntimeError, match="refusing to rerun"):
        delay.final_test_evaluation()
    delay._report_serialization_preflight()


def test_within_fold_sigmoid_preserves_order_under_prevalence_shift():
    from src.delay import _fit_sigmoid

    # Between-period shifts oppose the within-period relationship.
    p = np.repeat([0.1, 0.2, 0.7, 0.8], 10)
    folds = np.repeat([0, 1], 20)
    y = np.concatenate([[1] * n + [0] * (10 - n) for n in [7, 9, 1, 3]])
    calibrated = _fit_sigmoid(p, y, folds).predict_proba(p[:, None])[:, 1]
    assert calibrated[-1] > calibrated[0]
    np.testing.assert_allclose(calibrated.mean(), y.mean())


def test_report_recovers_from_saved_synthetic_predictions(tmp_path, monkeypatch):
    import json

    from src import delay_reporting as report

    for key, name in [
        ("OUT", "."),
        ("METRICS", "."),
        ("CHECKPOINT", "receipt.json"),
        ("TEST_PATH", "test.parquet"),
        ("MODEL_PATH", "model"),
    ]:
        monkeypatch.setattr(report, key, tmp_path / name)
    report.MODEL_PATH.write_bytes(b"never load an estimator for reporting")
    digest = report._sha(report.MODEL_PATH)
    frame = pd.DataFrame(
        {
            "order_id": ["a", "b"],
            "purchase_ts": pd.to_datetime(["2018-01-01", "2018-01-02"]),
            "label_late": [0, 1],
            "late_probability": [0.1, 0.8],
            "predicted_late": [0, 1],
            "model_hash": digest,
            "customer_state": "SP",
            "primary_seller_state": "SP",
            "primary_seller_id": "s",
            "multi_seller_order": False,
            "seller_cold_start": False,
            "distance_km": 0.0,
            "primary_category": "x",
            "item_revenue": 1.0,
            "estimated_delivery_days": 1.0,
        }
    )
    frame.rename(columns={"primary_seller_state": "seller_state"}).to_parquet(report.TEST_PATH)
    frame.to_parquet(tmp_path / "order_features_val.parquet")
    frame[["order_id", "purchase_ts", "late_probability", "label_late"]].to_parquet(
        tmp_path / "validation_predictions.parquet"
    )
    report.CHECKPOINT.write_text(
        json.dumps(
            {
                "test_predictions_hash": report._sha(report.TEST_PATH),
                "model_hash": digest,
                "rows": 2,
            }
        )
    )
    (tmp_path / "evaluation_manifest.json").write_text(json.dumps({"test_metrics": None}))
    (tmp_path / "model_manifest.json").write_text(
        json.dumps(
            {
                "model_hash": digest,
                "threshold_policy": {"threshold": 0.5},
                "risk_band_thresholds": {"low_medium": 0.3, "medium_high": 0.6},
                "validation_pr_auc_ci": {},
                "evaluation_status": "synthetic",
            }
        )
    )
    report.report_saved()
    assert json.loads((tmp_path / "delay_test.json").read_text())["confusion_matrix"] == [
        [1, 0],
        [0, 1],
    ]
