"""Metrics and validation-fitted logistics policies for delivery delay risk."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import PARAMS

DELAY = PARAMS["delay"]


def _number(value):
    return float(value) if np.isfinite(value) else None


def metrics_at_k(y_true, probability, shares=DELAY["top_k_shares"]):
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probability, dtype=float)
    order = np.argsort(-p, kind="stable")
    rows = {}
    for share in shares:
        count = max(1, int(np.ceil(len(y) * float(share))))
        chosen = order[:count]
        tp = int(y[chosen].sum())
        rows[f"{share:.0%}"] = {
            "flagged": count,
            "share": count / len(y),
            "late_captured": tp,
            "precision": tp / count,
            "recall": tp / int(y.sum()) if y.sum() else None,
            "lift": (tp / count) / float(y.mean()) if y.mean() else None,
            "threshold": float(p[order[count - 1]]),
        }
    return rows


def classification_metrics(y_true, probability, threshold=0.5):
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probability, dtype=float)
    prediction = p >= float(threshold)
    cm = confusion_matrix(y, prediction, labels=[0, 1]).tolist()
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "prevalence": _number(y.mean()),
        "average_precision": _number(average_precision_score(y, p)),
        "roc_auc": _number(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "brier": _number(brier_score_loss(y, p)),
        "precision": _number(precision_score(y, prediction, zero_division=0)),
        "recall": _number(recall_score(y, prediction, zero_division=0)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "confusion_matrix": cm,
        "top_k": metrics_at_k(y, p),
    }


def select_profit_policy(
    y_true, probability, cost, avoidable_loss, effectiveness, capacity_share=1.0
):
    """Select a validation threshold maximizing expected net value under stated assumptions."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probability, dtype=float)
    value = p * float(effectiveness) * float(avoidable_loss) - float(cost)
    threshold_candidates = np.unique(np.r_[0.0, value, np.inf])
    best = {"threshold": float("inf"), "flagged": 0, "expected_value_brl": 0.0}
    max_flagged = int(np.floor(len(y) * float(capacity_share)))
    for threshold in threshold_candidates:
        chosen = value >= threshold
        if int(chosen.sum()) > max_flagged:
            continue
        total = float(value[chosen].sum())
        if total > best["expected_value_brl"]:
            best = {
                "threshold": float(np.min(p[chosen])) if chosen.any() else float("inf"),
                "expected_value_brl": total,
                "flagged": int(chosen.sum()),
                "flagged_share": float(chosen.mean()),
                "cost_brl": float(cost),
                "avoidable_loss_brl": float(avoidable_loss),
                "effectiveness": float(effectiveness),
                "assumption_based": True,
            }
    return best


def assign_bands(probability, low_threshold, high_threshold):
    p = np.asarray(probability, dtype=float)
    return np.where(p >= high_threshold, "high", np.where(p >= low_threshold, "medium", "low"))


def block_bootstrap_ci(
    y_true,
    probability,
    purchase_ts,
    *,
    n_bootstrap=DELAY["bootstrap_n"],
    block_days=DELAY["bootstrap_block_days"],
    seed=DELAY["random_state"],
):
    """Percentile CI from shared resampled contiguous calendar blocks."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probability, dtype=float)
    dates = pd.to_datetime(pd.Series(purchase_ts)).dt.floor(f"{int(block_days)}D")
    unique_blocks = dates.drop_duplicates().to_numpy()
    if len(unique_blocks) < 2:
        return {"average_precision": None, "roc_auc": None, "block_days": int(block_days)}
    block_rows = {block: np.flatnonzero(dates.to_numpy() == block) for block in unique_blocks}
    rng = np.random.default_rng(seed)
    aps, rocs = [], []
    for _ in range(int(n_bootstrap)):
        sampled = rng.choice(unique_blocks, size=len(unique_blocks), replace=True)
        indices = np.concatenate([block_rows[block] for block in sampled])
        sample_y = y[indices]
        if sample_y.sum() == 0:
            continue
        aps.append(average_precision_score(sample_y, p[indices]))
        if np.unique(sample_y).size == 2:
            rocs.append(roc_auc_score(sample_y, p[indices]))

    def interval(values):
        return (
            [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]
            if values
            else None
        )

    return {
        "average_precision": interval(aps),
        "roc_auc": interval(rocs),
        "block_days": int(block_days),
        "bootstrap_replicates": int(n_bootstrap),
        "effective_replicates": int(len(aps)),
    }


def paired_block_bootstrap_verdict(
    y_true,
    probability_a,
    probability_b,
    purchase_ts,
    *,
    n_bootstrap=DELAY["bootstrap_n"],
    block_days=DELAY["bootstrap_block_days"],
    seed=DELAY["random_state"],
):
    """Paired AP difference interval using identical date-block samples for both models."""
    y = np.asarray(y_true, dtype=int)
    a = np.asarray(probability_a, dtype=float)
    b = np.asarray(probability_b, dtype=float)
    dates = pd.to_datetime(pd.Series(purchase_ts)).dt.floor(f"{int(block_days)}D")
    blocks = dates.drop_duplicates().to_numpy()
    row_map = {block: np.flatnonzero(dates.to_numpy() == block) for block in blocks}
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(int(n_bootstrap)):
        sample = rng.choice(blocks, size=len(blocks), replace=True)
        indices = np.concatenate([row_map[block] for block in sample])
        if y[indices].sum() == 0:
            continue
        differences.append(
            average_precision_score(y[indices], a[indices])
            - average_precision_score(y[indices], b[indices])
        )
    ci = [float(np.quantile(differences, 0.025)), float(np.quantile(differences, 0.975))]
    verdict = "A higher" if ci[0] > 0 else "B higher" if ci[1] < 0 else "no clear paired difference"
    return {
        "ap_difference_ci": ci,
        "verdict": verdict,
        "block_days": int(block_days),
        "bootstrap_replicates": int(n_bootstrap),
    }
