"""Power calculations and clearly labelled SIMULATED uplift utilities."""

import numpy as np
from scipy.integrate import trapezoid
from scipy.stats import norm

from .config import CHURN_PARAMS, PARAMS


def two_proportion_sample_size(p_control, p_treatment, *, alpha=0.05, power=0.8):
    """Normal-approximation sample size per arm for a two-sided two-proportion test."""
    p0, p1 = float(p_control), float(p_treatment)
    if not (0 < p0 < 1 and 0 < p1 < 1 and p0 != p1):
        raise ValueError("Proportions must be distinct and strictly between zero and one")
    pooled = (p0 + p1) / 2
    z_alpha = norm.ppf(1 - alpha / 2)
    z_power = norm.ppf(power)
    numerator = (
        z_alpha * np.sqrt(2 * pooled * (1 - pooled))
        + z_power * np.sqrt(p0 * (1 - p0) + p1 * (1 - p1))
    ) ** 2
    return int(np.ceil(numerator / (p1 - p0) ** 2))


def power_table(base_rate):
    rows = []
    for lift in (0.2, 0.3, 0.5, 1.0):
        p1 = min(float(base_rate) * (1 + lift), 0.999999)
        rows.append(
            {
                "effect": f"relative_{int(lift * 100)}pct",
                "control_rate": base_rate,
                "treatment_rate": p1,
                "n_per_arm": two_proportion_sample_size(base_rate, p1),
            }
        )
    for change in (0.0025, 0.005, 0.01):
        p1 = min(float(base_rate) + change, 0.999999)
        rows.append(
            {
                "effect": f"absolute_{change * 100:.2f}pp",
                "control_rate": base_rate,
                "treatment_rate": p1,
                "n_per_arm": two_proportion_sample_size(base_rate, p1),
            }
        )
    return rows


def simulated_outcomes(base_probability, treatment, eligible, relative_lift, *, seed):
    """Generate a SIMULATED binary outcome under a stated relative-lift scenario."""
    rng = np.random.default_rng(seed)
    baseline = np.asarray(base_probability, dtype=float)
    treatment = np.asarray(treatment, dtype=bool)
    eligible = np.asarray(eligible, dtype=bool)
    tau = np.where(eligible, np.minimum(baseline * relative_lift, 1 - baseline), 0.0)
    probability = np.clip(baseline + treatment * tau, 0, 1)
    outcome = rng.binomial(1, probability)
    return {
        "SIMULATED_outcome": outcome,
        "SIMULATED_true_tau": tau,
        "SIMULATED_probability": probability,
    }


def qini_curve(outcome, treatment, uplift):
    y, t, score = np.asarray(outcome), np.asarray(treatment), np.asarray(uplift)
    order = np.argsort(-score)
    treated = np.cumsum(t[order])
    control = np.cumsum(1 - t[order])
    treated_rate = np.divide(
        np.cumsum(y[order] * t[order]), treated, out=np.zeros(len(y), float), where=treated > 0
    )
    control_rate = np.divide(
        np.cumsum(y[order] * (1 - t[order])),
        control,
        out=np.zeros(len(y), float),
        where=control > 0,
    )
    qini = treated_rate - control_rate
    return {
        "fraction_targeted": np.arange(1, len(y) + 1) / max(len(y), 1),
        "incremental_rate": qini,
    }


def qini_coefficient(outcome, treatment, uplift):
    curve = qini_curve(outcome, treatment, uplift)["incremental_rate"]
    return float(trapezoid(curve, dx=1 / max(len(curve), 1)))


def _ranked_target_value(outcome, treatment, scores, share):
    order = np.argsort(-np.asarray(scores))[: max(1, int(np.ceil(len(scores) * share)))]
    selected_t, selected_y = np.asarray(treatment)[order], np.asarray(outcome)[order]
    n_t, n_c = selected_t.sum(), len(order) - selected_t.sum()
    if n_t == 0 or n_c == 0:
        return 0.0
    return float(selected_y[selected_t].mean() - selected_y[~selected_t].mean())


def simulate_uplift(
    features,
    baseline,
    *,
    scenario,
    relative_lift,
    seed,
    holdout_share=0.15,
    contact_share=0.1,
    recency_days=90,
    margin_rate=0.20,
    contact_cost=2.0,
    avg_order_value=85.0,
    n_estimators=30,
):
    """Run one SIMULATED randomized population split and T-learner evaluation."""
    from lightgbm import LGBMClassifier
    from sklearn.model_selection import train_test_split

    rng = np.random.default_rng(seed)
    n = len(features)
    assignment = rng.binomial(1, 1 - holdout_share, n).astype(bool)
    recency = pd_numeric(features, "recency_days", np.inf)
    late = pd_numeric(features, "last_order_late", 0).astype(bool)
    eligible = late & (recency < recency_days)
    simulated = simulated_outcomes(baseline, assignment, eligible, relative_lift, seed=seed + 1)
    train_idx, eval_idx = train_test_split(
        np.arange(n),
        test_size=holdout_share,
        random_state=seed,
        stratify=simulated["SIMULATED_outcome"],
    )
    x = (
        features.select_dtypes(include=[np.number, "bool"])
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
        .astype("float32")
    )
    y, t = simulated["SIMULATED_outcome"], assignment.astype(int)
    arm_models = []
    for arm in (0, 1):
        idx = train_idx[(t[train_idx] == arm)]
        model = LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=0.03,
            num_leaves=7,
            max_depth=3,
            min_child_samples=50,
            reg_lambda=10,
            verbosity=-1,
            random_state=seed,
        )
        model.fit(x.iloc[idx], y[idx])
        arm_models.append(model)
    uplift = (
        arm_models[1].predict_proba(x.iloc[eval_idx])[:, 1]
        - arm_models[0].predict_proba(x.iloc[eval_idx])[:, 1]
    )
    result = {
        "scenario": scenario,
        "SIMULATED_seed": int(seed),
        "SIMULATED_qini_coefficient": qini_coefficient(y[eval_idx], t[eval_idx], uplift),
    }
    score_options = {
        "random": rng.random(len(eval_idx)),
        "propensity": np.asarray(baseline)[eval_idx],
        "uplift": uplift,
        "oracle": simulated["SIMULATED_true_tau"][eval_idx],
    }
    for name, score in score_options.items():
        result[f"SIMULATED_uplift_at_10_{name}"] = _ranked_target_value(
            y[eval_idx], t[eval_idx], score, contact_share
        )
        curve = qini_curve(y[eval_idx], t[eval_idx], score)["incremental_rate"]
        sample_points = np.linspace(0, len(curve) - 1, num=min(100, len(curve))).astype(int)
        result.setdefault("SIMULATED_qini_curves", {})[name] = curve[sample_points].tolist()
        selected = np.argsort(-score)[: max(1, int(np.ceil(len(eval_idx) * contact_share)))]
        incremental = simulated["SIMULATED_true_tau"][eval_idx][selected]
        result[f"SIMULATED_expected_profit_brl_{name}"] = float(
            np.sum(incremental * margin_rate * avg_order_value - contact_cost)
        )
    result["SIMULATED_n_eval"] = int(len(eval_idx))
    result["SIMULATED_outcome_rate"] = float(y[eval_idx].mean())
    return result


def pd_numeric(frame, column, default):
    import pandas as pd

    if column not in frame:
        return np.full(len(frame), default)
    return pd.to_numeric(frame[column], errors="coerce").fillna(default).to_numpy()


def main():
    from pathlib import Path

    import joblib
    import pandas as pd

    root = Path(__file__).resolve().parents[1]
    train = pd.read_parquet(root / "data/processed/features/customer_features_train.parquet")
    base_rate = float(train["label_repeat"].mean())
    report = {"base_repeat_rate_train": base_rate, "power": power_table(base_rate)}
    (root / "metrics").mkdir(exist_ok=True)
    (root / "metrics/power_analysis.json").write_text(
        __import__("json").dumps(report, indent=2) + "\n"
    )
    model = joblib.load(root / "models/churn_pipeline.joblib")
    val = pd.read_parquet(root / "data/processed/features/customer_features_val.parquet")
    x = val.drop(
        columns=["customer_unique_id", "snapshot", "split", "label_repeat"], errors="ignore"
    )
    baseline = model.predict_proba(x)
    reports = []
    for scenario, lift in (
        ("A", CHURN_PARAMS["uplift"]["scenario_a_relative_lift"]),
        ("B", CHURN_PARAMS["uplift"]["scenario_b_relative_lift"]),
    ):
        for offset in range(CHURN_PARAMS["uplift"]["n_sim_seeds"]):
            reports.append(
                simulate_uplift(
                    x,
                    baseline,
                    scenario=scenario,
                    relative_lift=lift,
                    seed=PARAMS["common"]["random_state"] + offset,
                    holdout_share=CHURN_PARAMS["uplift"]["holdout_share"],
                    contact_share=CHURN_PARAMS["top_k_share"],
                    recency_days=CHURN_PARAMS["uplift"]["eligibility_recency_days"],
                    margin_rate=CHURN_PARAMS["economics"]["margin_rate"],
                    contact_cost=CHURN_PARAMS["economics"]["contact_cost_brl"],
                    avg_order_value=float(train["avg_order_value"].median()),
                    n_estimators=CHURN_PARAMS["uplift"]["sim_model_n_estimators"],
                )
            )
    report["SIMULATED_uplift_runs"] = reports
    simulated_frame = pd.DataFrame(reports)
    report["SIMULATED_summary"] = {
        scenario: {
            metric: {
                "mean": float(group[metric].mean()),
                "sd": float(group[metric].std(ddof=1)),
            }
            for metric in simulated_frame.columns
            if metric.startswith("SIMULATED_uplift_at_10_")
            or metric.startswith("SIMULATED_expected_profit_brl_")
            or metric == "SIMULATED_qini_coefficient"
        }
        for scenario, group in simulated_frame.groupby("scenario")
    }
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for axis, scenario in zip(axes, ("A", "B")):
        scenario_runs = simulated_frame.loc[simulated_frame["scenario"].eq(scenario)]
        for policy in ("random", "propensity", "uplift", "oracle"):
            curves = np.asarray([entry[policy] for entry in scenario_runs["SIMULATED_qini_curves"]])
            axis.plot(np.linspace(0, 1, curves.shape[1]), curves.mean(axis=0), label=policy)
        axis.set_title(f"SIMULATED scenario {scenario}")
        axis.set_xlabel("Fraction targeted")
        axis.legend()
    axes[0].set_ylabel("Cumulative treated-control rate difference")
    figure.tight_layout()
    figure_path = root / "docs" / "figures" / "uplift_simulated_qini.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=150)
    plt.close(figure)
    (root / "metrics/uplift_simulated.json").write_text(
        __import__("json").dumps(report, indent=2) + "\n"
    )
    print(f"Wrote SIMULATED uplift runs: {len(reports)}")


if __name__ == "__main__":
    main()
