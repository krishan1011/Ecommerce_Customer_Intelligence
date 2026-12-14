"""Metrics for non-negative daily demand and revenue forecasts."""

import numpy as np


def forecast_metrics(actual, predicted, training, seasonal_period=7):
    """Calculate forecast metrics with explicit undefined-denominator handling."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    training = np.asarray(training, dtype=float)
    error = predicted - actual
    scale = (
        float(np.mean(np.abs(training[seasonal_period:] - training[:-seasonal_period])))
        if len(training) > seasonal_period
        else 0.0
    )
    actual_sum = float(np.abs(actual).sum())
    actual_total = float(actual.sum())
    smape_denominator = np.abs(actual) + np.abs(predicted)
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "wape": float(np.abs(error).sum() / actual_sum) if actual_sum else None,
        "smape": (
            float(
                np.mean(
                    np.divide(
                        2 * np.abs(error),
                        smape_denominator,
                        out=np.zeros_like(error),
                        where=smape_denominator != 0,
                    )
                )
            )
            if len(actual)
            else None
        ),
        "mase": float(np.mean(np.abs(error)) / scale) if scale else None,
        "mase_unavailable_reason": (
            "zero or unavailable training seasonal-naive scale" if not scale else None
        ),
        "bias": float(np.mean(error)),
        "absolute_aggregate_error": float(abs(predicted.sum() - actual_total)),
        "percentage_aggregate_error": (
            float((predicted.sum() - actual_total) / actual_total) if actual_total else None
        ),
    }
