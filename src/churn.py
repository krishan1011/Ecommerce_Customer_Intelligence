"""Phase 9 leakage-conscious repeat-purchase modeling and scoring."""

import argparse
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .config import CHURN_PARAMS, DATA_PROCESSED, FEATURES_PARAMS, MODELS_DIR, PARAMS, ROOT
from .metrics_churn import (
    bootstrap_ci,
    classification_metrics,
    paired_bootstrap_difference,
    reliability_data,
)

ID_COLUMNS = ["customer_unique_id", "snapshot", "split", "label_repeat"]
MONEY_COLUMNS = {"monetary_total", "monetary_avg", "avg_order_value", "avg_price", "avg_freight"}
CATEGORICAL_COLUMNS = {"state", "region", "top_category", "preferred_payment_type"}


def _read_split(split, feature_dir):
    frame = pd.read_parquet(Path(feature_dir) / f"customer_features_{split}.parquet")
    y = frame["label_repeat"].astype(int).to_numpy()
    groups = frame["customer_unique_id"].astype(str).to_numpy()
    x = frame.drop(columns=ID_COLUMNS, errors="ignore")
    return {"X": x, "y": y, "groups": groups, "frame": frame}


def load_splits(feature_dir=DATA_PROCESSED / "features", *, include_test=True):
    """Load split features; identities are returned only for grouped resampling."""
    output = {}
    splits = ("train", "val", "test") if include_test else ("train", "val")
    for split in splits:
        output[split] = _read_split(split, feature_dir)
    return output


def build_preprocessors(X):
    """Create linear and tree preprocessors; fitting occurs only in model.fit(train)."""
    categorical = [c for c in X.columns if c in CATEGORICAL_COLUMNS]
    boolean = list(X.select_dtypes(include=["bool", "boolean"]).columns)
    numeric = [c for c in X.columns if c not in CATEGORICAL_COLUMNS | set(boolean)]
    money = [c for c in MONEY_COLUMNS if c in numeric]
    other_numeric = [c for c in numeric if c not in money]
    log_money = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )
    linear = ColumnTransformer(
        [
            ("money", log_money, money),
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                other_numeric,
            ),
            (
                "category",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20)),
                    ]
                ),
                categorical,
            ),
            ("boolean", "passthrough", boolean),
        ],
        remainder="drop",
    )
    tree = ColumnTransformer(
        [
            (
                "money",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                    ]
                ),
                money,
            ),
            (
                "numeric",
                SimpleImputer(strategy="median", add_indicator=True),
                other_numeric,
            ),
            (
                "category",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20)),
                    ]
                ),
                categorical,
            ),
            ("boolean", "passthrough", boolean),
        ],
        remainder="drop",
    )
    return {"linear": linear, "tree": tree}


def make_ladder(X):
    preprocessors = build_preprocessors(X)
    models = {
        "dummy": Pipeline(
            [("prep", preprocessors["linear"]), ("model", DummyClassifier(strategy="prior"))]
        ),
        "logistic": Pipeline(
            [
                ("prep", preprocessors["linear"]),
                ("model", LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("prep", preprocessors["tree"]),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=10,
                        min_samples_leaf=30,
                        max_features="sqrt",
                        max_samples=0.5,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=PARAMS["common"]["random_state"],
                    ),
                ),
            ]
        ),
    }
    try:
        from lightgbm import LGBMClassifier

        models["lightgbm"] = Pipeline(
            [
                ("prep", preprocessors["tree"]),
                (
                    "model",
                    LGBMClassifier(
                        n_estimators=250,
                        learning_rate=0.03,
                        num_leaves=7,
                        max_depth=3,
                        min_child_samples=100,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=10.0,
                        class_weight="balanced",
                        verbosity=-1,
                        random_state=PARAMS["common"]["random_state"],
                    ),
                ),
            ]
        )
    except ImportError:
        pass
    return models


def _fit_estimator(estimator, train_x, train_y, val_x, val_y):
    """Fit preprocessing on train only; LightGBM uses validation early stopping."""
    model = estimator.named_steps["model"]
    if model.__class__.__module__.startswith("lightgbm"):
        prep = estimator.named_steps["prep"]
        prep.fit(train_x, train_y)
        transformed_train = prep.transform(train_x)
        transformed_val = prep.transform(val_x)
        from lightgbm import early_stopping

        model.fit(
            transformed_train,
            train_y,
            eval_set=[(transformed_val, val_y)],
            callbacks=[early_stopping(CHURN_PARAMS["cv"]["early_stopping_rounds"], verbose=False)],
        )
    else:
        estimator.fit(train_x, train_y)
    return estimator


def _time_aware_tune(models, train_data):
    """Search configured trials on the forward early-to-late train snapshot pair."""
    from scipy.stats import loguniform
    from sklearn.base import clone
    from sklearn.model_selection import ParameterSampler

    snapshots = pd.to_datetime(train_data["frame"]["snapshot"])
    early_date, late_date = snapshots.min(), snapshots.max()
    early = snapshots.eq(early_date).to_numpy()
    late = snapshots.eq(late_date).to_numpy().copy()
    early_groups = set(train_data["groups"][early])
    late &= ~pd.Series(train_data["groups"]).isin(early_groups).to_numpy()
    x_early, y_early = train_data["X"].loc[early], train_data["y"][early]
    x_late, y_late = train_data["X"].loc[late], train_data["y"][late]
    spaces = {
        "logistic": {"C": loguniform(0.01, 1.0)},
        "random_forest": {
            "min_samples_leaf": [30, 50, 80],
            "max_features": ["sqrt", 0.5],
            "n_estimators": [10, 15, 20],
        },
        "lightgbm": {
            "num_leaves": [4, 7, 10],
            "min_child_samples": [50, 100, 200],
            "reg_lambda": [5.0, 10.0, 20.0],
            "learning_rate": [0.02, 0.03, 0.05],
        },
    }
    reports = {}
    seed = PARAMS["common"]["random_state"]
    for name, space in spaces.items():
        if name not in models:
            continue
        prep = clone(models[name].named_steps["prep"])
        prep.fit(x_early, y_early)
        early_x = prep.transform(x_early)
        late_x = prep.transform(x_late)
        candidates = list(
            ParameterSampler(space, n_iter=CHURN_PARAMS["cv"]["tuning_trials"], random_state=seed)
        )
        best_score, best_params, trials = -np.inf, None, []
        for trial_number, parameters in enumerate(candidates, start=1):
            estimator = clone(models[name].named_steps["model"]).set_params(**parameters)
            if name == "lightgbm":
                from lightgbm import early_stopping

                estimator.fit(
                    early_x,
                    y_early,
                    eval_set=[(late_x, y_late)],
                    callbacks=[
                        early_stopping(CHURN_PARAMS["cv"]["early_stopping_rounds"], verbose=False)
                    ],
                )
            else:
                estimator.fit(early_x, y_early)
            probability = estimator.predict_proba(late_x)[:, 1]
            score = float(average_precision_score(y_late, probability))
            trials.append({"trial": trial_number, "params": parameters, "forward_pr_auc": score})
            if score > best_score:
                best_score, best_params = score, parameters
            try:
                from .tracking import log_metrics_safe, log_params_flat, start_run

                with start_run("churn", f"tune_{name}_{trial_number}"):
                    log_params_flat({"model": name, "trial": trial_number, "params": parameters})
                    log_metrics_safe({"forward_train_pr_auc": score})
            except ImportError:
                pass
        models[name].set_params(**{f"model__{key}": value for key, value in best_params.items()})
        reports[name] = {
            "trials": trials,
            "best_params": best_params,
            "best_forward_pr_auc": best_score,
            "fit_snapshot": early_date.date().isoformat(),
            "score_snapshot": late_date.date().isoformat(),
            "fit_rows": int(early.sum()),
            "score_rows": int(late.sum()),
        }
    return reports


class ChurnModel:
    """Serializable repeat-purchase model plus validation-frozen calibration and policy."""

    def __init__(self, pipeline, calibrator, threshold, feature_list, metadata, risk_cuts):
        self.pipeline = pipeline
        self.calibrator = calibrator
        self.threshold = float(threshold)
        self.feature_list = list(feature_list)
        self.metadata = metadata
        self.risk_cuts = tuple(float(value) for value in risk_cuts)

    def predict_proba(self, df):
        raw = self.pipeline.predict_proba(df[self.feature_list])[:, 1]
        return np.clip(self.calibrator.predict_proba(raw.reshape(-1, 1))[:, 1], 0, 1)

    def churn_probability(self, df):
        return 1.0 - self.predict_proba(df)

    def risk_band(self, df):
        probs = self.churn_probability(df)
        return np.where(
            probs <= self.risk_cuts[0],
            "low",
            np.where(probs <= self.risk_cuts[1], "medium", "high"),
        )

    def score(self, df):
        output = pd.DataFrame(index=df.index)
        output["repeat_prob"] = self.predict_proba(df)
        output["churn_prob"] = 1 - output["repeat_prob"]
        output["risk_band"] = self.risk_band(df)
        return output


# `python -m src.churn` executes the file as __main__; persist a stable import path.
ChurnModel.__module__ = "src.churn"


def expected_profit(probabilities, avg_order_value, *, cost, persuadable, margin, share=None):
    p = np.asarray(probabilities, dtype=float)
    values = np.broadcast_to(np.asarray(avg_order_value, dtype=float), p.shape)
    benefit = p * float(persuadable) * float(margin) * values
    order = np.argsort(-p)
    if share is not None:
        order = order[: max(1, int(np.ceil(len(p) * float(share))))]
    return float(np.sum(benefit[order] - float(cost)))


def choose_threshold(probabilities, avg_order_value, *, cost, persuadable, margin):
    p = np.asarray(probabilities, dtype=float)
    candidates = np.unique(np.r_[0.0, p, np.nextafter(1.0, 0.0)])
    results = [
        (
            expected_profit(
                p[p >= threshold],
                np.asarray(avg_order_value)[p >= threshold],
                cost=cost,
                persuadable=persuadable,
                margin=margin,
            ),
            threshold,
        )
        for threshold in candidates
    ]
    return max(results, key=lambda item: item[0])[1], max(results, key=lambda item: item[0])[0]


class _IsotonicCalibrator:
    def __init__(self, model):
        self.model = model

    def predict_proba(self, values):
        probability = np.clip(self.model.predict(np.asarray(values).ravel()), 0, 1)
        return np.column_stack([1 - probability, probability])


_IsotonicCalibrator.__module__ = "src.churn"


def _crossfit_calibration(raw, y, groups, folds, seed):
    from sklearn.isotonic import IsotonicRegression
    from sklearn.model_selection import StratifiedGroupKFold

    raw, y, groups = np.asarray(raw), np.asarray(y), np.asarray(groups)
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    predictions = {"sigmoid": np.zeros(len(y)), "isotonic": np.zeros(len(y))}
    for train, valid in splitter.split(raw.reshape(-1, 1), y, groups):
        sigmoid = LogisticRegression(C=1e6, max_iter=500).fit(raw[train].reshape(-1, 1), y[train])
        predictions["sigmoid"][valid] = sigmoid.predict_proba(raw[valid, None])[:, 1]
        isotonic = IsotonicRegression(out_of_bounds="clip").fit(raw[train], y[train])
        predictions["isotonic"][valid] = isotonic.predict(raw[valid])
    briers = {
        method: float(np.mean((y - probability) ** 2))
        for method, probability in predictions.items()
    }
    # Decision rule: keep sigmoid unless isotonic improves Brier by >1% relative,
    # because isotonic creates tied step scores with few positives (~300) and hurts ranking/lift.
    sig_brier = briers["sigmoid"]
    iso_brier = briers["isotonic"]
    rel_improvement = (sig_brier - iso_brier) / sig_brier if sig_brier > 0 else 0.0
    chosen = "isotonic" if rel_improvement > 0.01 else "sigmoid"
    if chosen == "sigmoid":
        final = LogisticRegression(C=1e6, max_iter=500).fit(raw[:, None], y)
    else:
        final = _IsotonicCalibrator(IsotonicRegression(out_of_bounds="clip").fit(raw, y))
    return (
        predictions[chosen],
        final,
        {
            "chosen": chosen,
            "crossfit_brier": briers,
            "rel_improvement": rel_improvement,
        },
    )


def final_test_evaluation(model, models, feature_dir, *, validation_scores, val_scores):
    """The sole function that reads the reserved test split."""
    test_data = _read_split("test", feature_dir)
    test_frame = test_data["frame"]
    test_x = test_data["X"][model.feature_list]
    probabilities = model.predict_proba(test_x)
    result = classification_metrics(
        test_data["y"], probabilities, model.threshold, CHURN_PARAMS["top_k_share"]
    )
    result["ci"] = {
        metric: bootstrap_ci(
            test_data["y"],
            probabilities,
            test_data["groups"],
            n=CHURN_PARAMS["bootstrap_n"],
            seed=PARAMS["common"]["random_state"],
            metric=metric,
        )
        for metric in ("pr_auc", "roc_auc", "lift_at_10")
    }
    test_predictions = {
        name: estimator.predict_proba(test_x)[:, 1] for name, estimator in models.items()
    }
    result["ladder"] = {
        name: classification_metrics(
            test_data["y"], scores, model.threshold, CHURN_PARAMS["top_k_share"]
        )
        for name, scores in test_predictions.items()
    }
    for name, scores in test_predictions.items():
        result["ladder"][name]["ci"] = {
            metric: bootstrap_ci(
                test_data["y"],
                scores,
                test_data["groups"],
                n=CHURN_PARAMS["bootstrap_n"],
                seed=PARAMS["common"]["random_state"],
                metric=metric,
            )
            for metric in ("pr_auc", "roc_auc", "lift_at_10")
        }
    result["paired_bootstrap"] = {}
    champion = model.metadata["champion"]
    comparison_model = "lightgbm" if "lightgbm" in test_predictions else champion
    for competitor in ("logistic", "dummy"):
        if competitor not in test_predictions or competitor == comparison_model:
            continue
        result["paired_bootstrap"][f"{comparison_model}_minus_{competitor}"] = {
            metric: {
                "validation": paired_bootstrap_difference(
                    val_scores["y"],
                    val_scores[comparison_model],
                    val_scores[competitor],
                    val_scores["groups"],
                    n=CHURN_PARAMS["bootstrap_n"],
                    seed=PARAMS["common"]["random_state"],
                    metric=metric,
                ),
                "test": paired_bootstrap_difference(
                    test_data["y"],
                    test_predictions[comparison_model],
                    test_predictions[competitor],
                    test_data["groups"],
                    n=CHURN_PARAMS["bootstrap_n"],
                    seed=PARAMS["common"]["random_state"],
                    metric=metric,
                ),
            }
            for metric in ("pr_auc", "lift_at_10")
        }
    result["reliability"] = reliability_data(test_data["y"], probabilities)
    result["slices"] = _test_slices(test_frame, test_data["y"], probabilities)
    return result


def _test_slices(frame, y, probability):
    masks = {}
    if "has_multiple_orders" in frame:
        masks["multiple_orders"] = (
            frame["has_multiple_orders"].fillna(False).astype(bool).to_numpy()
        )
        masks["single_order"] = ~masks["multiple_orders"]
    if "customer_unique_id" in frame:
        masks["seen_in_train"] = frame["customer_unique_id"].isin(_TRAIN_IDS).to_numpy()
        masks["unseen_in_train"] = ~masks["seen_in_train"]
    if "monetary_total" in frame:
        tier = pd.qcut(
            frame["monetary_total"].rank(method="first"), 3, labels=["low", "mid", "high"]
        )
        for label in ("low", "mid", "high"):
            masks[f"value_{label}"] = (tier == label).to_numpy()
    if "state" in frame:
        top = frame["state"].value_counts().head(5).index
        masks["top_states"] = frame["state"].isin(top).to_numpy()
        masks["other_states"] = ~masks["top_states"]
    result = {}
    for name, mask in masks.items():
        if mask.sum() == 0:
            continue
        metric = classification_metrics(
            y[mask], probability[mask], 0.5, CHURN_PARAMS["top_k_share"]
        )
        positive = int(np.asarray(y)[mask].sum())
        result[name] = {
            "n": int(mask.sum()),
            "positives": positive,
            "pr_auc": metric["pr_auc"],
            "unreliable": positive < 30,
        }
    return result


def validation_ladder(feature_dir):
    """Fit the model ladder on configured train rows and return validation metrics only."""
    data = load_splits(feature_dir, include_test=False)
    estimators = make_ladder(data["train"]["X"])
    predictions = {}
    metrics = {}
    for name, estimator in estimators.items():
        _fit_estimator(
            estimator,
            data["train"]["X"],
            data["train"]["y"],
            data["val"]["X"],
            data["val"]["y"],
        )
        probability = estimator.predict_proba(data["val"]["X"])[:, 1]
        predictions[name] = probability
        metrics[name] = classification_metrics(
            data["val"]["y"], probability, 0.5, CHURN_PARAMS["top_k_share"]
        )
    best = max(metrics, key=lambda name: metrics[name]["pr_auc"])
    return metrics, predictions[best], data["val"]["frame"]


def robustness():
    """Compare later-snapshot training and H=120 validation behavior; never loads test."""
    root = ROOT
    h90_metrics, h90_scores, h90_val = validation_ladder(DATA_PROCESSED / "features")
    h120_metrics, h120_scores, h120_val = validation_ladder(DATA_PROCESSED / "features_h120")
    later_dir = DATA_PROCESSED / "features_later_snapshot"
    later_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        frame = pd.read_parquet(DATA_PROCESSED / "features" / f"customer_features_{split}.parquet")
        if split == "train":
            latest = frame["snapshot"].max()
            frame = frame.loc[pd.to_datetime(frame["snapshot"]).eq(pd.Timestamp(latest))]
        frame.to_parquet(later_dir / f"customer_features_{split}.parquet", index=False)
    later_metrics, later_scores, _ = validation_ladder(later_dir)
    h90_top = set(
        h90_val.loc[
            np.argsort(-h90_scores)[: int(len(h90_scores) * CHURN_PARAMS["top_k_share"])],
            "customer_unique_id",
        ]
    )
    h120_top = set(
        h120_val.loc[
            np.argsort(-h120_scores)[: int(len(h120_scores) * CHURN_PARAMS["top_k_share"])],
            "customer_unique_id",
        ]
    )
    report = {
        "h90_validation_ladder": h90_metrics,
        "h120_validation_ladder": h120_metrics,
        "later_snapshot_train_validation_ladder": later_metrics,
        "top_decile_membership_jaccard_h90_h120": len(h90_top & h120_top)
        / max(len(h90_top | h120_top), 1),
        "note": "Robustness comparisons use validation only; no test split is loaded.",
    }
    target = root / "metrics" / "churn_robustness.json"
    target.write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    return report


def interpret():
    """Validation-only permutation importance and calibration figures."""
    import matplotlib.pyplot as plt
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import train_test_split

    model = joblib.load(MODELS_DIR / "churn_pipeline.joblib")
    val = _read_split("val", DATA_PROCESSED / "features")
    sample, _ = train_test_split(
        np.arange(len(val["y"])),
        train_size=min(5000, len(val["y"])),
        stratify=val["y"],
        random_state=PARAMS["common"]["random_state"],
    )
    x = val["X"].iloc[sample]
    y = val["y"][sample]
    importance = permutation_importance(
        model.pipeline,
        x,
        y,
        scoring="average_precision",
        n_repeats=2,
        random_state=PARAMS["common"]["random_state"],
        n_jobs=1,
    )
    table = pd.DataFrame(
        {"feature": x.columns, "mean_ap_drop": importance.importances_mean}
    ).sort_values("mean_ap_drop", ascending=False)
    target_dir = ROOT / "docs" / "figures"
    target_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(ROOT / "metrics" / "churn_permutation_importance.csv", index=False)
    chart = table.head(10).sort_values("mean_ap_drop")
    figure, axis = plt.subplots(figsize=(9, 6))
    axis.barh(chart["feature"], chart["mean_ap_drop"])
    axis.set_xlabel("Validation PR-AUC decrease after permutation")
    axis.set_title("Churn model feature reliance; validation sample")
    figure.tight_layout()
    figure.savefig(target_dir / "churn_permutation_importance.png", dpi=150)
    plt.close(figure)
    raw_val = model.pipeline.predict_proba(val["X"][model.feature_list])[:, 1]
    calibrated, _, calibration_methods = _crossfit_calibration(
        raw_val,
        val["y"],
        val["groups"],
        CHURN_PARAMS["cv"]["validation_folds"],
        PARAMS["common"]["random_state"],
    )
    reliability = reliability_data(val["y"], calibrated)
    figure, axis = plt.subplots(figsize=(6, 6))
    axis.plot(reliability["predicted"], reliability["observed"], marker="o")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
    axis.set_xlabel("Mean predicted repeat probability")
    axis.set_ylabel("Observed repeat rate")
    axis.set_title("Customer-grouped cross-fitted validation calibration")
    figure.tight_layout()
    figure.savefig(target_dir / "churn_reliability.png", dpi=150)
    plt.close(figure)
    report = {
        "top_features": table.head(10).to_dict(orient="records"),
        "permutation_repeats": 2,
        "validation_sample_rows": int(len(sample)),
        "shap_status": "skipped: optional shap dependency unavailable or not run",
        "reliability_validation_crossfit": reliability,
        "calibration_method": calibration_methods["chosen"],
        "raw_validation_prediction_mean": float(raw_val.mean()),
        "calibrated_validation_prediction_mean": float(calibrated.mean()),
    }
    (ROOT / "metrics" / "churn_interpretation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


_TRAIN_IDS = set()


def train(
    feature_dir=DATA_PROCESSED / "features",
    output_path=MODELS_DIR / "churn_pipeline.joblib",
    *,
    evaluate_test=True,
    metrics_path=None,
):
    from sklearn.metrics import brier_score_loss

    data = load_splits(feature_dir, include_test=False)
    global _TRAIN_IDS
    _TRAIN_IDS = set(data["train"]["groups"])
    models = make_ladder(data["train"]["X"])
    validation_predictions = {}
    reports = {"ladder": {}, "assumptions": CHURN_PARAMS["economics"]}
    reports["time_aware_tuning"] = _time_aware_tune(models, data["train"])
    best_name, best_model, best_score = None, None, -np.inf
    for name, estimator in models.items():
        print(f"Fitting {name} on train rows={len(data['train']['y']):,}", flush=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _fit_estimator(
                estimator,
                data["train"]["X"],
                data["train"]["y"],
                data["val"]["X"],
                data["val"]["y"],
            )
        val_raw = estimator.predict_proba(data["val"]["X"])[:, 1]
        validation_predictions[name] = val_raw
        val_metric = classification_metrics(
            data["val"]["y"], val_raw, 0.5, CHURN_PARAMS["top_k_share"]
        )
        val_metric["ci"] = {
            metric: bootstrap_ci(
                data["val"]["y"],
                val_raw,
                data["val"]["groups"],
                n=CHURN_PARAMS["bootstrap_n"],
                seed=PARAMS["common"]["random_state"],
                metric=metric,
            )
            for metric in ("pr_auc", "roc_auc", "lift_at_10")
        }
        reports["ladder"][name] = {"validation": val_metric}
        if val_metric["pr_auc"] > best_score:
            best_name, best_model, best_score = name, estimator, val_metric["pr_auc"]
    # Calibration, threshold selection, and model freeze use validation only.
    val_raw = validation_predictions[best_name]
    calibrated_cv, calibrator, calibration_scores = _crossfit_calibration(
        val_raw,
        data["val"]["y"],
        data["val"]["groups"],
        CHURN_PARAMS["cv"]["validation_folds"],
        PARAMS["common"]["random_state"],
    )
    economics = CHURN_PARAMS["economics"]
    avg_value = float(data["train"]["frame"]["avg_order_value"].median())
    threshold, profit = choose_threshold(
        calibrated_cv,
        np.full(len(calibrated_cv), avg_value),
        cost=economics["contact_cost_brl"],
        persuadable=economics["persuadable_share"],
        margin=economics["margin_rate"],
    )
    frozen = ChurnModel(
        best_model,
        calibrator,
        threshold,
        list(data["train"]["X"].columns),
        {"champion": best_name, "validation_pr_auc": best_score},
        np.quantile(1 - calibrated_cv, [1 / 3, 2 / 3]),
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(frozen, output_path)
    test_report = None
    if evaluate_test:
        # The test dataframe is first accessed here, after the model and policy are frozen.
        test_report = final_test_evaluation(
            frozen,
            models,
            feature_dir,
            validation_scores=calibrated_cv,
            val_scores={
                "y": data["val"]["y"],
                "groups": data["val"]["groups"],
                **validation_predictions,
            },
        )
        reports["test"] = test_report
    reports["calibration"] = {
        "brier_before": float(brier_score_loss(data["val"]["y"], val_raw)),
        "brier_crossfit_after": float(brier_score_loss(data["val"]["y"], calibrated_cv)),
        "method": "sigmoid vs isotonic; customer-grouped stratified cross-fitting",
        "chosen_method": calibration_scores["chosen"],
        "crossfit_brier_by_method": calibration_scores["crossfit_brier"],
    }
    reports["policy"] = {
        "threshold": float(threshold),
        "validation_expected_profit_brl": float(profit),
        "average_order_value_train_median_brl": avg_value,
        "top_10pct_expected_profit_brl": expected_profit(
            calibrated_cv,
            np.full(len(calibrated_cv), avg_value),
            cost=economics["contact_cost_brl"],
            persuadable=economics["persuadable_share"],
            margin=economics["margin_rate"],
            share=CHURN_PARAMS["top_k_share"],
        ),
        "sensitivity": [
            {
                "contact_cost_brl": float(cost),
                "persuadable_share": float(persuadable),
                "threshold": float(policy[0]),
                "expected_profit_brl": float(policy[1]),
            }
            for cost in economics["sensitivity_contact_costs_brl"]
            for persuadable in economics["sensitivity_persuadable_shares"]
            for policy in [
                choose_threshold(
                    calibrated_cv,
                    np.full(len(calibrated_cv), avg_value),
                    cost=cost,
                    persuadable=persuadable,
                    margin=economics["margin_rate"],
                )
            ]
        ],
    }
    reports["champion"] = best_name
    path = Path(metrics_path) if metrics_path else ROOT / "metrics" / "churn.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reports, indent=2, default=float) + "\n", encoding="utf-8")
    try:
        from .tracking import (
            log_artifact_if_exists,
            log_metrics_safe,
            log_params_flat,
            register_model,
            start_run,
        )

        with start_run("churn", f"train_{best_name}") as run:
            log_params_flat(
                {
                    "model": best_name,
                    "economics": economics,
                    "horizon": FEATURES_PARAMS["horizon_days"],
                }
            )
            logged_metrics = {"validation_pr_auc": best_score}
            if test_report:
                logged_metrics.update(
                    {
                        "test_pr_auc": test_report["pr_auc"],
                        "test_lift_at_10": test_report["lift_at_10"],
                    }
                )
            log_metrics_safe(logged_metrics)
            import mlflow.sklearn

            mlflow.sklearn.log_model(
                frozen,
                artifact_path="churn_model",
                skops_trusted_types=[
                    "src.churn.ChurnModel",
                    "src.churn._IsotonicCalibrator",
                    "numpy.dtype",
                ],
            )
            log_artifact_if_exists(path)
            version = register_model(run.info.run_id, "churn_model", "churn_model", "champion")
            reports["mlflow"] = {
                "run_id": run.info.run_id,
                "champion_version": str(version.version),
            }
    except Exception as exc:  # local model remains usable if tracking server is unavailable
        reports["mlflow"] = {"error": type(exc).__name__}
    path.write_text(json.dumps(reports, indent=2, default=float) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "champion": best_name,
                "validation_pr_auc": best_score,
                "test_pr_auc": test_report["pr_auc"] if test_report else None,
                "model": str(output_path),
            },
            indent=2,
        )
    )
    return reports


def score():
    from .validation import validate_table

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
    from .actions import assign_actions

    scores = assign_actions(frame, scores)
    output = DATA_PROCESSED / "scores" / "customer_churn_scores.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(output, index=False)
    validate_table(scores, "customer_churn_scores")
    print(f"Wrote {len(scores):,} rows to {output}")


def main():
    parser = argparse.ArgumentParser(description="Phase 9 churn model")
    parser.add_argument("command", choices=["train", "score", "robustness", "interpret"])
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--metrics-path", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        train(evaluate_test=not args.validation_only, metrics_path=args.metrics_path)
    elif args.command == "score":
        score()
    elif args.command == "robustness":
        print(json.dumps(robustness(), indent=2))
    else:
        print(json.dumps(interpret(), indent=2))


if __name__ == "__main__":
    sys.modules.setdefault("src.churn", sys.modules[__name__])
    main()
