import numpy as np
import pandas as pd
import pytest

from src.config import DATA_PROCESSED, MODELS_DIR, ROOT


@pytest.mark.skipif(
    not (MODELS_DIR / "churn_pipeline.joblib").exists(), reason="trained model artifact absent"
)
def test_churn_artifacts_load_and_score_validation_rows():
    pytest.importorskip("lightgbm")
    import joblib

    model = joblib.load(MODELS_DIR / "churn_pipeline.joblib")
    frame = pd.read_parquet(DATA_PROCESSED / "features" / "customer_features_val.parquet").head(5)
    x = frame.drop(columns=["customer_unique_id", "snapshot", "split", "label_repeat"])
    probabilities = model.predict_proba(x)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    assert 0 < model.threshold < 1
    assert (ROOT / "docs" / "model_card_churn.md").exists()


@pytest.mark.skipif(
    not (DATA_PROCESSED / "scores" / "customer_scores.parquet").exists(),
    reason="customer score artifact absent",
)
def test_customer_score_grain_and_probabilities():
    frame = pd.read_parquet(DATA_PROCESSED / "scores" / "customer_scores.parquet")
    assert frame["customer_unique_id"].is_unique
    assert frame["repeat_prob"].between(0, 1).all()
    assert frame["churn_prob"].between(0, 1).all()
