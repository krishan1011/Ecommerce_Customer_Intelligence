import json
from itertools import product

import numpy as np
import pandas as pd
import pandera as pa

from .delay import (
    CHECKPOINT,
    METRICS,
    MODEL_PATH,
    OUT,
    SCORE_OUT,
    TEST_PATH,
    _native,
    _sha,
    _slice_metrics,
)
from .delay import (
    DELAY_PARAMS as CFG,
)
from .metrics_delay import (
    assign_bands,
    block_bootstrap_ci,
    classification_metrics,
    select_profit_policy,
)


def validate_predictions(frame):
    pa.DataFrameSchema(
        {
            "order_id": pa.Column(str, unique=True),
            "purchase_ts": pa.Column(pa.DateTime),
            "label_late": pa.Column(int, pa.Check.isin([0, 1])),
            "late_probability": pa.Column(float, pa.Check.in_range(0, 1)),
        },
        coerce=True,
    ).validate(frame)


def _development_rows():
    manifest = json.loads((OUT / "model_manifest.json").read_text())
    if _sha(MODEL_PATH) != manifest["model_hash"]:
        raise ValueError("Delay model does not match its manifest")
    pred = pd.read_parquet(OUT / "validation_predictions.parquet")
    validate_predictions(pred)
    columns = [
        "order_id",
        "primary_seller_id",
        "customer_state",
        "primary_seller_state",
        "distance_km",
        "multi_seller_order",
        "seller_cold_start",
        "primary_category",
        "estimated_delivery_days",
        "item_revenue",
    ]
    features = pd.read_parquet(OUT / "order_features_val.parquet", columns=columns)
    frame = pred.merge(features, on="order_id", validate="one_to_one").rename(
        columns={"primary_seller_state": "seller_state", "primary_seller_id": "seller_id"}
    )
    if len(frame) != len(pred) or len(frame) != len(features):
        raise ValueError("Incomplete validation join")
    bands = manifest["risk_band_thresholds"]
    frame["risk_band"] = assign_bands(
        frame.late_probability, bands["low_medium"], bands["medium_high"]
    )
    frame["recommended_action"] = np.select(
        [
            frame.risk_band.eq("high") & frame.multi_seller_order,
            frame.risk_band.eq("high"),
            frame.risk_band.eq("medium"),
        ],
        ["prioritize coordination", "proactive logistics review", "monitor fulfillment"],
        default="normal processing",
    )
    threshold = manifest["threshold_policy"]["threshold"]
    return frame, manifest, np.inf if threshold is None else threshold


def score_development():
    """Publish only validation scores. The retracted July run must stay separate."""
    frame, manifest, threshold = _development_rows()
    scores = frame.drop(columns=["label_late", "raw_probability"]).assign(
        prediction_time=frame.purchase_ts,
        model_hash=manifest["model_hash"],
        model_version=str(manifest["mlflow_champion_version"]),
        evaluation_split="validation",
        predicted_late=(frame.late_probability >= threshold).astype(int),
    )
    prob = pa.Check.in_range(0, 1)
    pa.DataFrameSchema(
        {
            "order_id": pa.Column(str, unique=True),
            "customer_unique_id": pa.Column(str),
            "prediction_time": pa.Column(pa.DateTime),
            "late_probability": pa.Column(float, prob),
            "risk_band": pa.Column(str, pa.Check.isin(["low", "medium", "high"])),
            "recommended_action": pa.Column(str),
            "model_version": pa.Column(str),
        },
        coerce=True,
    ).validate(scores)
    summary = scores.groupby("seller_id", as_index=False).agg(
        orders=("order_id", "size"),
        prediction_time=("prediction_time", "max"),
        mean_predicted_late_probability=("late_probability", "mean"),
        high_risk_order_share=("risk_band", lambda x: x.eq("high").mean()),
        model_version=("model_version", "first"),
    )
    pa.DataFrameSchema(
        {
            "seller_id": pa.Column(str, unique=True),
            "orders": pa.Column(int, pa.Check.gt(0)),
            "prediction_time": pa.Column(pa.DateTime),
            "model_version": pa.Column(str),
            "mean_predicted_late_probability": pa.Column(float, prob),
            "high_risk_order_share": pa.Column(float, prob),
        },
        coerce=True,
    ).validate(summary)
    SCORE_OUT.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(SCORE_OUT / "order_delay_scores.parquet", index=False)
    summary.to_parquet(SCORE_OUT / "seller_delay_summary.parquet", index=False)
    return scores


def _economics(frame):
    y, p = frame.label_late, frame.late_probability
    scenarios = []
    for cost, loss, effect in product(
        CFG["sensitivity_intervention_costs_brl"],
        CFG["sensitivity_avoidable_losses_brl"],
        CFG["sensitivity_effectiveness"],
    ):
        policy = select_profit_policy(y, p, cost, loss, effect, CFG["operational_capacity_share"])
        chosen = p.ge(policy["threshold"])
        scenarios.append(
            {
                "cost_brl": cost,
                "avoidable_loss_brl": loss,
                "effectiveness": effect,
                **policy,
                "validation_late_flagged": int(y[chosen].sum()),
                "simulated_net_brl": float(y[chosen].sum() * effect * loss - chosen.sum() * cost),
            }
        )
    return {
        "title": "SIMULATED validation scenarios. Intervention effects are assumed.",
        "scenarios": scenarios,
    }


def _write(name, payload):
    (METRICS / name).write_text(json.dumps(_native(payload), indent=2, allow_nan=False) + "\n")


def report_saved():
    """Recreate reports from saved predictions without importing any fitted estimator."""
    receipt = json.loads(CHECKPOINT.read_text())
    if _sha(TEST_PATH) != receipt["test_predictions_hash"]:
        raise ValueError("Saved test predictions disagree with the holdout receipt")
    test = pd.read_parquet(TEST_PATH)
    validate_predictions(test)
    if not test.model_hash.eq(receipt["model_hash"]).all() or len(test) != receipt["rows"]:
        raise ValueError("Wrong holdout model or row count")
    original = json.loads((OUT / "evaluation_manifest.json").read_text())
    metrics = original["test_metrics"]
    if metrics is None:
        frozen = json.loads((OUT / "model_manifest.json").read_text())
        if frozen["model_hash"] != receipt["model_hash"]:
            raise ValueError("Missing matching frozen policy")
        cutoff = frozen["threshold_policy"]["threshold"]
        cutoff = np.inf if cutoff is None else cutoff
        metrics = classification_metrics(test.label_late, test.late_probability, cutoff)
        metrics["bootstrap_ci"] = block_bootstrap_ci(
            test.label_late, test.late_probability, test.purchase_ts
        )
        metrics["slices"] = _slice_metrics(test, cutoff)
    from sklearn.metrics import f1_score

    frame, manifest, threshold = _development_rows()
    current = classification_metrics(frame.label_late, frame.late_probability, threshold)
    current["slices"] = _slice_metrics(frame, threshold)
    current["mean_probability"] = frame.late_probability.mean()
    current["bootstrap_ci"] = manifest["validation_pr_auc_ci"]
    current["model_hash"] = manifest["model_hash"]
    current["status"] = manifest["evaluation_status"]
    for row in current["top_k"].values():
        row["SIMULATED_net_brl"] = (
            row["late_captured"]
            * CFG["estimated_avoidable_loss_brl"]
            * CFG["assumed_intervention_effectiveness"]
            - row["flagged"] * CFG["intervention_cost_brl"]
        )
    _write("delay_development.json", current)
    _write("delay_economic_sensitivity.json", _economics(frame))
    _write(
        "delay_test.json",
        {
            **metrics,
            "status": receipt.get("status", "frozen"),
            "model_hash": receipt["model_hash"],
            "f1": f1_score(test.label_late, test.predicted_late, zero_division=0),
        },
    )
    return current
