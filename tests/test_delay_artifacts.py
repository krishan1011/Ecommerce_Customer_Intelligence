import hashlib
import json

import numpy as np
import pandas as pd
import pytest


def test_saved_delay_model_and_test_checkpoint_when_available():
    joblib = pytest.importorskip("joblib")
    from src.delay import MODEL_PATH, OUT, TEST_PATH, DeliveryDelayModel

    if not MODEL_PATH.is_file():
        pytest.skip("Delay model artifact is absent")
    model = joblib.load(MODEL_PATH)
    assert isinstance(model, DeliveryDelayModel)
    features = OUT / "order_features_val.parquet"
    if features.is_file():
        frame = pd.read_parquet(features).head(8)
        probabilities = model.predict_proba(frame)
        assert np.isfinite(probabilities).all()
        np.testing.assert_array_equal(model.score(frame).predicted_late, model.predict(frame))
        if (OUT / "validation_predictions.parquet").exists():
            pred = pd.read_parquet(OUT / "validation_predictions.parquet")
            np.testing.assert_allclose(probabilities, pred.late_probability.head(len(frame)))
        assert ((probabilities >= 0) & (probabilities <= 1)).all()
        assert set(model.assign_risk_band(frame)).issubset({"low", "medium", "high"})
        with pytest.raises(ValueError, match="Missing predictor"):
            model.predict_proba(pd.DataFrame())
    if TEST_PATH.is_file() and (OUT / "evaluation_manifest.json").is_file():
        manifest = json.loads((OUT / "evaluation_manifest.json").read_text(encoding="utf-8"))
        digest = hashlib.sha256(TEST_PATH.read_bytes()).hexdigest()
        assert digest == manifest["test_predictions_hash"]
        assert manifest["test_evaluation_count"] == 1
        from src.delay import final_test_evaluation

        with pytest.raises(RuntimeError, match="refusing to rerun"):
            final_test_evaluation()


def test_score_artifact_schema_when_available():
    from src.config import DATA_PROCESSED

    path = DATA_PROCESSED / "scores" / "order_delay_scores.parquet"
    if not path.is_file():
        pytest.skip("Delay score artifact is absent")
    frame = pd.read_parquet(path)
    required = {
        "order_id",
        "customer_unique_id",
        "purchase_ts",
        "late_probability",
        "risk_band",
        "recommended_action",
        "prediction_time",
        "evaluation_split",
        "model_version",
    }
    assert required.issubset(frame.columns)
    assert frame.order_id.is_unique
    assert frame.late_probability.between(0, 1).all()


def test_corrected_seller_priors_match_independent_event_counts():
    from src.config import DATA_PROCESSED, PARAMS
    from src.delay import OUT
    from src.delay_features import PROVENANCE_COLUMNS

    source = DATA_PROCESSED / "orders_enriched.parquet"
    saved = OUT / "order_features_all.parquet"
    if not saved.is_file() or not source.is_file():
        pytest.skip("Delay source and features required")
    cfg = PARAMS["delay"]
    frame = pd.read_parquet(saved)
    for col in PROVENANCE_COLUMNS:
        assert (frame[col].isna() | frame[col].lt(frame.purchase_ts)).all()
    items = pd.read_parquet(source, columns=["seller_id", "order_id"]).drop_duplicates()
    pairs = items.merge(frame[["order_id", "label_available_ts", "label_late"]], on="order_id")
    for row in frame.sample(40, random_state=cfg["random_state"]).itertuples():
        earlier = frame.loc[frame.label_available_ts < row.purchase_ts]
        if earlier.empty:
            continue
        prior = earlier.label_late.mean()
        assert row.global_historical_late_rate == pytest.approx(prior)
        sellers = items.loc[items.order_id.eq(row.order_id), "seller_id"]
        history = pairs[
            pairs.seller_id.isin(sellers) & pairs.label_available_ts.lt(row.purchase_ts)
        ]
        assert len(history) == row.seller_completed_order_count
        alpha = cfg["seller_smoothing_alpha"]
        rates = []
        for seller in sellers:
            outcomes = history[history.seller_id.eq(seller)].label_late
            rates.append((outcomes.sum() + alpha * prior) / (len(outcomes) + alpha))
        assert row.seller_historical_late_rate == pytest.approx(np.mean(rates))
        for days in cfg["seller_history_windows_days"]:
            start = row.purchase_ts - pd.Timedelta(days=days)
            count = history.label_available_ts.ge(start).sum()
            assert count == getattr(row, f"seller_completed_orders_last_{days}d")
