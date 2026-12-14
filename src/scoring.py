"""Run the churn scoring stage and write lightweight DVC metrics."""

import json

import pandas as pd

from .churn import score
from .config import ROOT


def main():
    score()
    scores = pd.read_parquet(
        ROOT / "data" / "processed" / "scores" / "customer_churn_scores.parquet"
    )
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
