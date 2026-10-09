"""Pure repeat-purchase classification metrics and customer bootstrap helpers."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


def lift_at_k(y_true, scores, share=0.1, sample_weight=None):
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(scores, dtype=float)
    weights = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    total = weights.sum()
    positive = np.sum(weights * y)
    if len(y) == 0 or total == 0 or positive == 0:
        return float("nan")
    target = max(1.0, np.ceil(total * share))
    chosen = np.zeros(len(y), dtype=float)
    remaining = target
    for idx in np.argsort(-p):
        chosen[idx] = min(weights[idx], remaining)
        remaining -= chosen[idx]
        if remaining <= 0:
            break
    return float(np.sum(chosen * y) / chosen.sum() / (positive / total))


def gain_curve(y_true, scores):
    y = np.asarray(y_true, dtype=int)
    order = np.argsort(-np.asarray(scores, dtype=float))
    total = y.sum()
    gains = np.cumsum(y[order]) / total if total else np.zeros(len(y))
    return {
        "fraction_contacted": np.arange(1, len(y) + 1) / max(len(y), 1),
        "fraction_captured": gains,
    }


def classification_metrics(y_true, scores, threshold=0.5, top_k_share=0.1):
    from sklearn.metrics import brier_score_loss

    y = np.asarray(y_true, dtype=int)
    p = np.asarray(scores, dtype=float)
    pred = p >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "no_skill": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
        "lift_at_10": lift_at_k(y, p, top_k_share),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "brier": float(brier_score_loss(y, p)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _group_members(groups):
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    return inverse, int(inverse.max() + 1)


def bootstrap_ci(y_true, scores, groups, *, n=1000, seed=42, metric="pr_auc"):
    y, p, g = np.asarray(y_true), np.asarray(scores), np.asarray(groups)
    inverse, group_count = _group_members(g)
    fn = (
        average_precision_score
        if metric == "pr_auc"
        else roc_auc_score if metric == "roc_auc" else None
    )
    if metric == "lift_at_10":
        fn = lift_at_k
    if fn is None:
        raise ValueError(f"Unsupported bootstrap metric: {metric}")
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(int(n)):
        sampled = rng.integers(0, group_count, size=group_count)
        weights = np.bincount(sampled, minlength=group_count)[inverse]
        if np.sum(weights * y) == 0 or np.sum(weights * (1 - y)) == 0:
            continue
        if metric == "lift_at_10":
            values.append(fn(y, p, 0.1, sample_weight=weights))
        else:
            values.append(fn(y, p, sample_weight=weights))
    if not values:
        return {"low": float("nan"), "high": float("nan"), "n": 0}
    return {
        "low": float(np.quantile(values, 0.025)),
        "high": float(np.quantile(values, 0.975)),
        "n": len(values),
    }


def paired_bootstrap_difference(y_true, first, second, groups, *, n=1000, seed=42, metric="pr_auc"):
    y, a, b, g = map(np.asarray, (y_true, first, second, groups))
    inverse, group_count = _group_members(g)
    rng = np.random.default_rng(seed)
    fn = average_precision_score if metric == "pr_auc" else lift_at_k
    values = []
    for _ in range(int(n)):
        sampled = rng.integers(0, group_count, size=group_count)
        weights = np.bincount(sampled, minlength=group_count)[inverse]
        if np.sum(weights * y) == 0 or np.sum(weights * (1 - y)) == 0:
            continue
        if metric == "lift_at_10":
            values.append(fn(y, a, sample_weight=weights) - fn(y, b, sample_weight=weights))
        else:
            values.append(fn(y, a, sample_weight=weights) - fn(y, b, sample_weight=weights))
    return (
        {
            "low": float(np.quantile(values, 0.025)),
            "high": float(np.quantile(values, 0.975)),
            "n": len(values),
        }
        if values
        else {"low": float("nan"), "high": float("nan"), "n": 0}
    )


def reliability_data(y_true, scores, bins=10):
    from sklearn.calibration import calibration_curve

    observed, predicted = calibration_curve(y_true, scores, n_bins=bins, strategy="quantile")
    return {"predicted": predicted.tolist(), "observed": observed.tolist()}
