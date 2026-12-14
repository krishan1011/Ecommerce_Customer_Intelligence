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
    features = OUT / "features" / "order_features_validation.parquet"
    if features.is_file():
        frame = pd.read_parquet(features).head(8)
        probabilities = model.predict_proba(frame)
        assert np.isfinite(probabilities).all()
        assert ((probabilities >= 0) & (probabilities <= 1)).all()
        assert set(model.assign_risk_band(frame)).issubset({"low", "medium", "high"})
        with pytest.raises(ValueError, match="Missing predictor"):
            model.predict_proba(pd.DataFrame())
    if TEST_PATH.is_file():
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
