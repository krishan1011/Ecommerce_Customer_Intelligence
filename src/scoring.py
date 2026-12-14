"""Run the churn scoring stage and write lightweight DVC metrics."""

import json

import joblib
import pandas as pd

from .actions import assign_actions
from .churn import ID_COLUMNS
from .config import DATA_PROCESSED, MODELS_DIR, ROOT
from .validation import validate_table


def main():
    model = joblib.load(MODELS_DIR / "churn_pipeline.joblib")
    frame = pd.read_parquet(DATA_PROCESSED / "features" / "latest_customer_features.parquet")
    scores = model.score(frame.drop(columns=ID_COLUMNS, errors="ignore"))
    scores.insert(0, "customer_unique_id", frame["customer_unique_id"].astype(str).to_numpy())
    scores["snapshot"] = pd.to_datetime(frame["snapshot"]).to_numpy()
    scores["value_tier"] = (
        pd.qcut(frame["monetary_total"].rank(method="first"), 3, labels=["low", "mid", "high"])
        .astype(str)
        .to_numpy()
    )
    scores = assign_actions(frame, scores)
    validate_table(scores, "customer_churn_scores")
    output = DATA_PROCESSED / "scores" / "customer_churn_scores.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(output, index=False)
    metrics = {
        "customers_scored": int(len(scores)),
        "snapshot": pd.to_datetime(scores["snapshot"]).min().date().isoformat(),
        "action_segment_counts": {
            str(segment): int(count)
            for segment, count in scores["action_segment"].value_counts().sort_index().items()
        },
        "service_recovery_customers": int(scores["service_recovery_flag"].sum()),
    }
    target = ROOT / "metrics" / "churn_scoring.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
