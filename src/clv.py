"""Leakage-aware BG/NBD and Gamma-Gamma customer value estimation."""

import json

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, hyp2f1, logsumexp

from .config import DATA_PROCESSED, PARAMS, ROOT


def _paired_rank_bootstrap(y, first, second, groups, *, repeats, seed):
    """Fast paired customer bootstrap for PR-AUC and lift@10 comparisons."""
    from sklearn.metrics import average_precision_score

    y = np.asarray(y, dtype=int)
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    n_groups = int(inverse.max() + 1)
    rng = np.random.default_rng(seed)
    values = {"pr_auc": [], "lift_at_10": []}

    def weighted_lift(scores, weights):
        order = np.argsort(-scores, kind="stable")
        target = max(1, int(np.ceil(weights.sum() * 0.1)))
        sorted_weights = weights[order]
        prior = np.cumsum(sorted_weights) - sorted_weights
        selected = np.clip(target - prior, 0, sorted_weights)
        positives = np.sum(weights * y)
        if positives <= 0 or target <= 0:
            return np.nan
        return float((np.sum(selected * y[order]) / target) / (positives / weights.sum()))

    for _ in range(int(repeats)):
        sample = rng.integers(0, n_groups, size=n_groups)
        weights = np.bincount(sample, minlength=n_groups)[inverse].astype(float)
        if np.sum(weights * y) <= 0 or np.sum(weights * (1 - y)) <= 0:
            continue
        values["pr_auc"].append(
            average_precision_score(y, first, sample_weight=weights)
            - average_precision_score(y, second, sample_weight=weights)
        )
        values["lift_at_10"].append(weighted_lift(first, weights) - weighted_lift(second, weights))
    return {
        metric: {
            "low": float(np.quantile(samples, 0.025)),
            "high": float(np.quantile(samples, 0.975)),
            "n": len(samples),
        }
        for metric, samples in values.items()
    }


def summary_data(orders, customer_ids, cutoff):
    """Build BG/NBD sufficient statistics using orders strictly before cutoff."""
    cutoff = pd.Timestamp(cutoff)
    ids = pd.Index(pd.Series(customer_ids, dtype="string").astype(str), name="customer_unique_id")
    history = orders.loc[pd.to_datetime(orders["purchase_ts"]) < cutoff].copy()
    history["customer_unique_id"] = history["customer_unique_id"].astype(str)
    history["purchase_ts"] = pd.to_datetime(history["purchase_ts"])
    history = history.sort_values(["customer_unique_id", "purchase_ts", "order_id"])
    history["item_revenue"] = pd.to_numeric(history["item_revenue"], errors="coerce")
    history["order_number"] = history.groupby("customer_unique_id").cumcount()
    grouped = history.groupby("customer_unique_id", sort=False)
    first = grouped["purchase_ts"].first().reindex(ids)
    last = grouped["purchase_ts"].last().reindex(ids)
    count = grouped.size().reindex(ids, fill_value=0)
    repeat_mean = (
        history.loc[history["order_number"] > 0]
        .groupby("customer_unique_id")["item_revenue"]
        .mean()
        .reindex(ids)
    )
    frequency = (count - 1).clip(lower=0)
    recency = ((last - first).dt.total_seconds() / 86400).fillna(0).clip(lower=0)
    age = ((cutoff - first).dt.total_seconds() / 86400).fillna(0).clip(lower=0)
    return pd.DataFrame(
        {
            "customer_unique_id": ids.astype(str),
            "frequency": frequency.to_numpy(dtype=int),
            "recency": recency.to_numpy(dtype=float),
            "T": age.to_numpy(dtype=float),
            "monetary_value": repeat_mean.fillna(0).to_numpy(dtype=float),
        }
    )


def empirical_bayes_shrinkage(history, summary):
    """Estimate the repeat-order mean for one-timers with a normal-normal prior."""
    repeated = summary.loc[summary["frequency"] > 0, "customer_unique_id"].astype(str)
    transactions = history.loc[
        history["customer_unique_id"].astype(str).isin(repeated), "item_revenue"
    ].astype(float)
    global_mean = (
        float(transactions.mean()) if len(transactions) else float(history["item_revenue"].mean())
    )
    if not np.isfinite(global_mean):
        global_mean = 0.0
    grouped = history.loc[history["customer_unique_id"].astype(str).isin(repeated)].copy()
    grouped["customer_unique_id"] = grouped["customer_unique_id"].astype(str)
    customer_means = grouped.groupby("customer_unique_id")["item_revenue"].mean()
    counts = grouped.groupby("customer_unique_id")["item_revenue"].size()
    if customer_means.size > 1:
        within = float(
            grouped.groupby("customer_unique_id")["item_revenue"].var().dropna().median()
        )
        within = max(within, 0.0) if np.isfinite(within) else 0.0
        between = float(customer_means.var(ddof=1) - within * np.mean(1.0 / counts))
        tau2 = max(between, 0.0)
    else:
        within, tau2 = 0.0, 0.0
    weights = tau2 / (tau2 + within / counts.clip(lower=1)) if tau2 + within > 0 else counts * 0.0
    shrunk = global_mean + weights * (customer_means - global_mean)
    return {
        "global_repeat_mean": global_mean,
        "tau2_between": float(tau2),
        "sigma2_within": float(within),
        "weights": weights.to_dict(),
        "means": shrunk.to_dict(),
    }


def monthly_discounted_value(monthly_purchases, average_order_value, margin_rate, discount_rate):
    """Discount monthly expected gross margin to present value."""
    counts = np.asarray(monthly_purchases, dtype=float)
    aov = np.asarray(average_order_value, dtype=float)
    months = np.arange(1, len(counts) + 1, dtype=float)
    return float(np.sum(counts * aov * float(margin_rate) / (1 + float(discount_rate)) ** months))


def value_deciles(values):
    """Assign deterministic value deciles, with 10 as the highest value."""
    values = pd.Series(values).astype(float)
    ranks = values.rank(method="first", ascending=True)
    return np.ceil(ranks / len(ranks) * 10).clip(1, 10).astype(int)


def actual_repeat_counts(orders, customer_ids, cutoff, horizon_days):
    cutoff = pd.Timestamp(cutoff)
    end = cutoff + pd.Timedelta(days=int(horizon_days))
    ids = pd.Index(pd.Series(customer_ids, dtype="string").astype(str))
    mask = orders["customer_unique_id"].astype(str).isin(ids)
    mask &= pd.to_datetime(orders["purchase_ts"]).ge(cutoff)
    mask &= pd.to_datetime(orders["purchase_ts"]).lt(end)
    return (
        orders.loc[mask]
        .groupby(orders.loc[mask, "customer_unique_id"].astype(str))["order_id"]
        .nunique()
        .reindex(ids, fill_value=0)
        .to_numpy(dtype=int)
    )


def fit_bgnbd(summary, penalizer):
    # lifetimes==0.11.3 was attempted on the supplied cohorts, but its optimizer
    # did not converge on the sparse Olist repeat-purchase histories. Use the
    # mathematically equivalent SciPy likelihood fallback for deterministic fits.
    return _fit_scipy_bgnbd(summary, penalizer)


class _ScipyBGNBD:
    def __init__(self, params):
        self.r, self.alpha, self.a, self.b = params

    def conditional_expected_number_of_purchases_up_to_time(self, t, frequency, recency, T):
        x = np.asarray(frequency, dtype=float)
        tx = np.asarray(recency, dtype=float)
        age = np.asarray(T, dtype=float)
        r, alpha, a, b = self.r, self.alpha, self.a, self.b
        aa, bb, cc = r + x, b + x, a + b + x - 1
        z = t / (alpha + age + t)
        with np.errstate(all="ignore"):
            hyp = np.log(hyp2f1(aa, bb, cc, z))
            alt = np.log(hyp2f1(cc - aa, cc - bb, cc, z)) + (cc - aa - bb) * np.log1p(-z)
            hyp = np.where(np.isfinite(hyp), hyp, alt)
            first = (a + b + x - 1) / max(a - 1, 1e-8)
            second = 1 - np.exp(hyp + (r + x) * np.log((alpha + age) / (alpha + age + t)))
            denominator = 1 + (x > 0) * (a / np.maximum(b + x - 1, 1e-10)) * (
                (alpha + age) / (alpha + tx)
            ) ** (r + x)
            pred = first * second / denominator
        return np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0).clip(0)

    def conditional_probability_alive(self, frequency, recency, T):
        x = np.asarray(frequency, dtype=float)
        rec = np.asarray(recency, dtype=float)
        age = np.asarray(T, dtype=float)
        odds_log = (self.r + x) * np.log((self.alpha + age) / (self.alpha + rec)) + np.log(
            self.a / (self.b + np.maximum(x, 1) - 1)
        )
        return np.where(x == 0, 1.0, 1 / (1 + np.exp(np.clip(odds_log, -700, 700))))


def _fit_scipy_bgnbd(summary, penalizer):
    freq = summary["frequency"].to_numpy(dtype=float)
    rec = summary["recency"].to_numpy(dtype=float) / 30.4375
    age = summary["T"].to_numpy(dtype=float) / 30.4375

    def objective(log_params):
        r, alpha, a, b = np.exp(log_params)
        with np.errstate(all="ignore"):
            a1 = gammaln(r + freq) - gammaln(r) + r * np.log(alpha)
            a2 = gammaln(a + b) + gammaln(b + freq) - gammaln(b) - gammaln(a + b + freq)
            a3 = -(r + freq) * np.log(alpha + age)
            a4 = np.log(a) - np.log(b + np.maximum(freq, 1) - 1) - (r + freq) * np.log(rec + alpha)
            terms = np.vstack([a3, np.where(freq > 0, a4, -np.inf)])
            log_likelihood = a1 + a2 + logsumexp(terms, axis=0)
            value = -np.mean(log_likelihood) + float(penalizer) * np.sum(np.exp(2 * log_params))
        return float(value) if np.isfinite(value) else 1e100

    best = None
    for initial in ([0.1, 10.0, 0.1, 10.0], [0.5, 2.0, 0.5, 2.0], [1.0, 1.0, 1.0, 1.0]):
        result = minimize(
            objective,
            np.log(initial),
            method="L-BFGS-B",
            bounds=[(-8, 8), (-8, 8), (0.01, 8), (-8, 8)],
            options={"maxiter": 2000, "ftol": 1e-10},
        )
        if np.isfinite(result.fun) and (best is None or result.fun < best.fun):
            best = result
    if best is None or not np.isfinite(best.fun):
        raise RuntimeError("SciPy BG/NBD fallback could not find finite parameters")
    return _ScipyBGNBD(np.exp(best.x))


def _expected_orders(model, summary, horizon_days):
    return model.conditional_expected_number_of_purchases_up_to_time(
        float(horizon_days) / 30.4375,
        summary["frequency"],
        summary["recency"] / 30.4375,
        summary["T"] / 30.4375,
    )


def choose_penalizer(orders, validation, config):
    cutoff = pd.to_datetime(validation["snapshot"].iloc[0])
    summary = summary_data(orders, validation["customer_unique_id"], cutoff)
    actual = actual_repeat_counts(
        orders,
        validation["customer_unique_id"],
        cutoff,
        config["evaluation_horizon_days"],
    )
    rows = []
    for penalty in config["penalizer_grid"]:
        try:
            model = fit_bgnbd(summary, penalty)
            predicted = _expected_orders(model, summary, config["evaluation_horizon_days"])
            error = float(np.mean(np.abs(np.asarray(predicted) - actual)))
        except Exception as exc:
            from lifetimes.utils import ConvergenceError

            if not isinstance(exc, (ConvergenceError, FloatingPointError, ValueError)):
                raise
            predicted = np.full(len(summary), np.nan)
            error = float("inf")
        rows.append(
            {
                "penalizer": float(penalty),
                "mae_repeat_orders_90d": error,
                "mean_predicted": (
                    float(np.nanmean(predicted)) if np.isfinite(predicted).any() else None
                ),
                "mean_actual": float(np.mean(actual)),
            }
        )
    table = pd.DataFrame(rows).sort_values(["mae_repeat_orders_90d", "penalizer"])
    if not np.isfinite(table["mae_repeat_orders_90d"]).any():
        raise RuntimeError("No BG/NBD penalizer converged on the validation cohort")
    return float(table.iloc[0]["penalizer"]), table


def score_snapshot(orders, features, config, penalizer):
    from lifetimes import GammaGammaFitter

    cutoff = pd.to_datetime(features["snapshot"].iloc[0])
    summary = summary_data(orders, features["customer_unique_id"], cutoff)
    history = orders.loc[pd.to_datetime(orders["purchase_ts"]) < cutoff].copy()
    history["customer_unique_id"] = history["customer_unique_id"].astype(str)
    bgnbd = fit_bgnbd(summary, penalizer)
    gg_corr = (
        summary.loc[summary["frequency"] > 0, ["frequency", "monetary_value"]].corr().iloc[0, 1]
    )
    gg_corr = float(gg_corr) if np.isfinite(gg_corr) else None
    positive = summary["frequency"] > 0
    gamma_gamma = None
    if positive.sum() >= 2 and gg_corr is not None and gg_corr < 0.1:
        gamma_gamma = GammaGammaFitter(penalizer_coef=config["gamma_gamma_penalizer_coef"])
        gamma_gamma.fit(
            summary.loc[positive, "frequency"].to_numpy(dtype=float),
            summary.loc[positive, "monetary_value"].to_numpy(dtype=float),
        )
        repeat_aov = gamma_gamma.conditional_expected_average_profit(
            summary["frequency"].to_numpy(dtype=float),
            summary["monetary_value"].to_numpy(dtype=float),
        )
        gamma_method = "Gamma-Gamma conditional expected average profit"
    else:
        gamma_method = (
            "empirical-Bayes shrinkage fallback; Gamma-Gamma correlation assumption failed"
        )
        repeat_aov = np.zeros(len(summary), dtype=float)
    shrink = empirical_bayes_shrinkage(history, summary)
    repeat_aov = np.asarray(repeat_aov, dtype=float)
    for index, customer_id in enumerate(summary["customer_unique_id"].astype(str)):
        if summary.loc[index, "frequency"] == 0:
            repeat_aov[index] = shrink["means"].get(customer_id, shrink["global_repeat_mean"])
    repeat_aov = np.clip(np.nan_to_num(repeat_aov, nan=shrink["global_repeat_mean"]), 0, None)

    horizon_months = int(config["horizon_months"])
    cumulative = []
    for month in range(1, horizon_months + 1):
        cumulative.append(
            np.nan_to_num(
                np.asarray(
                    bgnbd.conditional_expected_number_of_purchases_up_to_time(
                        month,
                        summary["frequency"],
                        summary["recency"] / 30.4375,
                        summary["T"] / 30.4375,
                    ),
                    dtype=float,
                ),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
        )
    monthly = np.diff(np.vstack([np.zeros(len(summary)), *cumulative]), axis=0).clip(0)
    discount = np.arange(1, horizon_months + 1, dtype=float)[:, None]
    clv = np.sum(
        monthly
        * repeat_aov[None, :]
        * float(config["margin_rate"])
        / (1 + float(config["monthly_discount_rate"])) ** discount,
        axis=0,
    )
    output = summary[["customer_unique_id"]].copy()
    output["frequency"] = summary["frequency"].astype(int)
    output["recency_days"] = summary["recency"]
    output["customer_age_days"] = summary["T"]
    output["p_alive"] = np.nan_to_num(
        np.asarray(
            bgnbd.conditional_probability_alive(
                summary["frequency"], summary["recency"] / 30.4375, summary["T"] / 30.4375
            ),
            dtype=float,
        ),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    output["expected_purchases_90d"] = np.asarray(
        _expected_orders(bgnbd, summary, config["evaluation_horizon_days"])
    )
    output["expected_purchases_12m"] = cumulative[-1]
    output["expected_value"] = repeat_aov
    output["clv_12m"] = np.maximum(clv, 0)
    output["clv_decile"] = value_deciles(output["clv_12m"])
    output["snapshot"] = cutoff
    output = output[
        [
            "customer_unique_id",
            "p_alive",
            "expected_purchases_90d",
            "expected_purchases_12m",
            "expected_value",
            "clv_12m",
            "clv_decile",
            "snapshot",
        ]
    ]
    metadata = {
        "snapshot": cutoff.date().isoformat(),
        "penalizer": float(penalizer),
        "gamma_gamma_frequency_monetary_correlation": gg_corr,
        "gamma_gamma_or_fallback": gamma_method,
        "shrinkage": {k: v for k, v in shrink.items() if k not in {"weights", "means"}},
        "customers": int(len(output)),
        "margin_rate": float(config["margin_rate"]),
        "monthly_discount_rate": float(config["monthly_discount_rate"]),
        "horizon_months": horizon_months,
        "bgnbd_parameters": {
            name: float(value)
            for name, value in zip(
                ("r", "alpha", "a", "b"),
                (bgnbd.r, bgnbd.alpha, bgnbd.a, bgnbd.b),
                strict=True,
            )
        },
        "gamma_gamma_parameters": (
            {key: float(value) for key, value in gamma_gamma.params_.to_dict().items()}
            if gamma_gamma is not None
            else None
        ),
        "top_decile_clv_share": float(
            output.loc[output["clv_decile"] == 10, "clv_12m"].sum()
            / max(output["clv_12m"].sum(), 1e-12)
        ),
        "clv_total_brl": float(output["clv_12m"].sum()),
    }
    return output, metadata


def _evaluation_rows(predicted, actual, baseline, prior_frequency):
    frame = pd.DataFrame(
        {"predicted": predicted, "actual": actual, "prior_frequency": prior_frequency}
    )
    frame["frequency_bucket"] = pd.cut(
        frame["prior_frequency"], [-np.inf, 0, 1, np.inf], labels=["0", "1", "2+"]
    )
    rows = []
    for bucket, part in frame.groupby("frequency_bucket", observed=True):
        rows.append(
            {
                "prior_repeat_bucket": str(bucket),
                "customers": int(len(part)),
                "actual_repeat_orders": int(part["actual"].sum()),
                "predicted_repeat_orders": float(part["predicted"].sum()),
                "mean_predicted": float(part["predicted"].mean()),
                "mean_actual": float(part["actual"].mean()),
                "baseline_mean_actual": float(baseline),
            }
        )
    return rows


def run():
    """Tune on validation, evaluate test once, and score the current customer base."""
    config = PARAMS["clv"]
    orders = pd.read_parquet(DATA_PROCESSED / "customer_orders.parquet")
    validation = pd.read_parquet(DATA_PROCESSED / "features" / "customer_features_val.parquet")
    test = pd.read_parquet(DATA_PROCESSED / "features" / "customer_features_test.parquet")
    latest = pd.read_parquet(DATA_PROCESSED / "features" / "latest_customer_features.parquet")
    penalty, tuning = choose_penalizer(orders, validation, config)
    evaluations = {}
    from .churn import ID_COLUMNS

    churn_model = joblib.load(ROOT / "models" / "churn_pipeline.joblib")
    validation_baseline = None
    for name, cohort in (("validation", validation), ("test", test)):
        cutoff = pd.to_datetime(cohort["snapshot"].iloc[0])
        history_summary = summary_data(orders, cohort["customer_unique_id"], cutoff)
        model = fit_bgnbd(history_summary, penalty)
        pred = np.asarray(
            _expected_orders(model, history_summary, config["evaluation_horizon_days"])
        )
        actual = actual_repeat_counts(
            orders, cohort["customer_unique_id"], cutoff, config["evaluation_horizon_days"]
        )
        baseline = float(actual.mean()) if name == "validation" else validation_baseline
        if name == "validation":
            validation_baseline = baseline
        y_binary = (actual > 0).astype(int)
        churn_predictions = churn_model.score(cohort.drop(columns=ID_COLUMNS, errors="ignore"))[
            "repeat_prob"
        ].to_numpy(dtype=float)
        groups = cohort["customer_unique_id"].astype(str).to_numpy()
        from sklearn.metrics import average_precision_score

        from .metrics_churn import lift_at_k

        ranking = {
            "expected_purchases_90d": {
                "pr_auc": float(average_precision_score(y_binary, pred)),
                "lift_at_10": float(lift_at_k(y_binary, pred)),
            },
            "phase9_repeat_prob": {
                "pr_auc": float(average_precision_score(y_binary, churn_predictions)),
                "lift_at_10": float(lift_at_k(y_binary, churn_predictions)),
            },
            "paired_difference_expected_minus_churn": _paired_rank_bootstrap(
                y_binary,
                pred,
                churn_predictions,
                groups,
                repeats=int(config["bootstrap_repeats"]),
                seed=int(config["bootstrap_seed"]),
            ),
        }
        predicted_deciles = value_deciles(pred)
        decile_frame = pd.DataFrame(
            {"decile": predicted_deciles, "predicted": pred, "actual": actual}
        )
        by_decile = [
            {
                "decile": int(decile),
                "customers": int(len(part)),
                "predicted_orders": float(part["predicted"].sum()),
                "actual_orders": int(part["actual"].sum()),
            }
            for decile, part in decile_frame.groupby("decile", observed=True)
        ]
        evaluations[name] = {
            "customers": len(actual),
            "actual_orders": int(actual.sum()),
            "predicted_orders": float(pred.sum()),
            "aggregate_relative_error": float((pred.sum() - actual.sum()) / max(actual.sum(), 1)),
            "mae": float(np.mean(np.abs(pred - actual))),
            "baseline_mae": float(np.mean(np.abs(baseline - actual))),
            "baseline_mean_repeat_purchases_per_customer_from_validation": float(
                validation_baseline if validation_baseline is not None else baseline
            ),
            "baseline_predicted_orders": float(baseline * len(actual)),
            "bgnbd_mean_predicted_orders_per_customer": float(pred.mean()),
            "by_prior_repeat_bucket": _evaluation_rows(
                pred, actual, baseline, history_summary["frequency"].to_numpy()
            ),
            "by_predicted_decile": by_decile,
            "ranking_comparison": ranking,
        }

    scored, metadata = score_snapshot(orders, latest, config, penalty)
    from .validation import validate_table

    validate_table(scored, "clv_predictions")
    score_path = DATA_PROCESSED / "scores" / "clv_predictions.parquet"
    score_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(score_path, index=False)
    report_tuning = tuning.replace([np.inf, -np.inf], np.nan).astype(object)
    report_tuning = report_tuning.where(pd.notna(report_tuning), None)
    result = {
        "penalizer_grid_validation": report_tuning.to_dict(orient="records"),
        "selected_penalizer": penalty,
        "validation": evaluations["validation"],
        "test": evaluations["test"],
        "scoring": metadata,
        "score_path": str(score_path),
    }
    metrics_path = ROOT / "metrics" / "clv.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    try:
        from .tracking import log_artifact_if_exists, log_metrics_safe, log_params_flat, start_run

        with start_run("clv", "scipy_bgnbd_gamma_gamma") as run:
            log_params_flat({"clv": config, "selected_penalizer": penalty})
            log_metrics_safe(
                {
                    "validation_mae": evaluations["validation"]["mae"],
                    "test_mae": evaluations["test"]["mae"],
                    "top_decile_clv_share": metadata["top_decile_clv_share"],
                }
            )
            log_artifact_if_exists(metrics_path)
            log_artifact_if_exists(score_path)
            result["mlflow_run_id"] = run.info.run_id
    except Exception as exc:
        result["mlflow_error"] = type(exc).__name__
    metrics_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] != "run":
        raise SystemExit("Usage: python -m src.clv [run]")
    print(json.dumps(run(), indent=2, allow_nan=False))
