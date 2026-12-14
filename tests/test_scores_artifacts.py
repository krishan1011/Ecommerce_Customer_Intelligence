from pathlib import Path

import pandas as pd
import pytest

from src.config import DATA_PROCESSED


def test_customer_scores_artifacts_when_present():
    score_path = DATA_PROCESSED / "scores" / "customer_scores.parquet"
    churn_path = DATA_PROCESSED / "scores" / "customer_churn_scores.parquet"
    if not Path(score_path).exists() or not Path(churn_path).exists():
        pytest.skip("DVC score artifacts are not present")
    scores = pd.read_parquet(score_path)
    churn = pd.read_parquet(churn_path)
    assert scores["customer_unique_id"].is_unique
    assert set(churn["customer_unique_id"].astype(str)) == set(
        scores["customer_unique_id"].astype(str)
    )
    for column in ("repeat_prob", "churn_prob", "p_alive"):
        assert scores[column].between(0, 1).all()
    assert scores["clv_12m"].ge(0).all()
    assert scores["clv_decile"].between(1, 10).all()
