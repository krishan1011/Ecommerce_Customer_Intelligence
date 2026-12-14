"""Build the unified customer action snapshot from frozen churn, segment, and CLV scores."""

import json
import warnings

import pandas as pd

from .actions import action_matrix, assign_actions
from .config import DATA_PROCESSED, PARAMS, ROOT
from .validation import validate_table


def build():
    score_dir = DATA_PROCESSED / "scores"
    churn = pd.read_parquet(score_dir / "customer_churn_scores.parquet")
    segments = pd.read_parquet(score_dir / "customer_segments.parquet")
    clv = pd.read_parquet(score_dir / "clv_predictions.parquet")
    features = pd.read_parquet(DATA_PROCESSED / "features" / "latest_customer_features.parquet")
    train_features = pd.read_parquet(
        DATA_PROCESSED / "features" / "customer_features_train.parquet"
    )
    for frame in (churn, segments, clv, features):
        frame["customer_unique_id"] = frame["customer_unique_id"].astype(str)
    merged = churn.merge(
        segments, on="customer_unique_id", suffixes=("", "_segment"), validate="one_to_one"
    )
    merged = merged.merge(
        clv, on="customer_unique_id", suffixes=("", "_clv"), validate="one_to_one"
    )
    merged = merged.drop(columns=["snapshot_segment", "snapshot_clv"], errors="ignore")
    if "clv_12m" in merged and merged["clv_12m"].notna().any():
        tier_values = merged["clv_12m"]
    else:
        warnings.warn(
            "CLV values unavailable; using latest-snapshot monetary_total for value_tier fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        tier_values = (
            features.set_index("customer_unique_id")
            .reindex(merged["customer_unique_id"])["monetary_total"]
            .reset_index(drop=True)
        )
    merged["value_tier"] = pd.qcut(
        tier_values.rank(method="first"), 3, labels=["low", "mid", "high"]
    ).astype(str)
    merged = assign_actions(features, merged)
    merged["snapshot"] = pd.to_datetime(features["snapshot"].iloc[0])
    validate_table(merged, "customer_action_scores")
    output = score_dir / "customer_scores.parquet"
    merged.to_parquet(output, index=False)

    average_order_value = float(train_features["avg_order_value"].mean())
    matrix = action_matrix(
        features,
        merged,
        economics=PARAMS["churn"]["economics"],
        avg_order_value=average_order_value,
    )
    action_path = ROOT / "metrics" / "action_matrix.json"
    action_path.parent.mkdir(parents=True, exist_ok=True)
    action_path.write_text(matrix.to_json(orient="records", indent=2) + "\n", encoding="utf-8")
    metrics = {
        "snapshot": pd.to_datetime(merged["snapshot"].iloc[0]).date().isoformat(),
        "customers": int(len(merged)),
        "segments": {str(k): int(v) for k, v in merged["segment_name"].value_counts().items()},
        "value_tiers": {str(k): int(v) for k, v in merged["value_tier"].value_counts().items()},
        "actions": {str(k): int(v) for k, v in merged["action_segment"].value_counts().items()},
        "service_recovery_customers": int(merged["service_recovery_flag"].sum()),
        "average_train_item_revenue_brl": average_order_value,
        "action_matrix": matrix.to_dict(orient="records"),
        "scores_path": str(output),
    }
    metrics_path = ROOT / "metrics" / "customer_scores.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return metrics


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] != "build":
        raise SystemExit("Usage: python -m src.scores build")
    print(json.dumps(build(), indent=2, allow_nan=False))
