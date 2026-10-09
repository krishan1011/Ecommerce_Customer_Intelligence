"""Customer action segments and service recovery prioritization."""

import numpy as np
import pandas as pd

ACTION_TEXT = {
    ("low", "low"): "No proactive contact; keep routine service available.",
    ("low", "mid"): "Use low-cost product discovery after a new purchase signal.",
    ("low", "high"): "Use relevant recommendations; offer only if expected profit is positive.",
    ("medium", "low"): "Use an inexpensive reminder only when contact is permitted.",
    ("medium", "mid"): "Test a modest offer only when expected profit is positive.",
    ("medium", "high"): "Check service issues first; offer only if expected profit is positive.",
    ("high", "low"): "Do not spend a high-cost offer; keep an opt-in reminder available.",
    ("high", "mid"): "Consider a low-cost offer after checking contact eligibility.",
    ("high", "high"): "Check service issues first; offer only if expected profit is positive.",
}


def assign_actions(features, scores):
    output = scores.copy()
    late = (
        features.get("last_order_late", pd.Series(False, index=features.index))
        .fillna(False)
        .astype(bool)
    )
    poor_review = pd.to_numeric(
        features.get("last_review_score", pd.Series(np.nan, index=features.index)), errors="coerce"
    ).le(2)
    output["service_recovery_flag"] = (late | poor_review).to_numpy()
    output["action_segment"] = [
        f"{band}_{tier}" for band, tier in zip(output["risk_band"], output["value_tier"])
    ]
    output["action_text"] = [
        ACTION_TEXT[(band, tier)] for band, tier in zip(output["risk_band"], output["value_tier"])
    ]
    return output


def action_matrix(frame, scores, *, economics, avg_order_value):
    rows = []
    for segment, group in scores.groupby("action_segment", observed=True):
        p = group["repeat_prob"].to_numpy()
        expected = (
            p * economics["persuadable_share"] * economics["margin_rate"] * avg_order_value
            - economics["contact_cost_brl"]
        )
        rows.append(
            {
                "action_segment": segment,
                "action": group["action_text"].iloc[0],
                "customers": len(group),
                "share": len(group) / max(len(scores), 1),
                "expected_profit_brl": float(expected.sum()),
            }
        )
    return pd.DataFrame(rows)
