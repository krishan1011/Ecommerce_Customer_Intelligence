"""Leakage-safe delivery delay training, checkpointed evaluation, and scoring CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import DATA_PROCESSED, MODELS_DIR, PARAMS, ROOT
from .delay_features import PREDICTOR_ALLOWLIST, build_and_save
from .metrics_delay import (
    assign_bands,
    block_bootstrap_ci,
    classification_metrics,
    paired_block_bootstrap_verdict,
    select_profit_policy,
)

DELAY_PARAMS = PARAMS["delay"]
OUT = DATA_PROCESSED / "delay"
SCORE_OUT = DATA_PROCESSED / "scores"
MODEL_PATH = MODELS_DIR / "delay_pipeline.joblib"
CHECKPOINT = ROOT / "docs" / "delay_holdout_receipt.json"
TEST_PATH = OUT / "test_predictions.parquet"
METRICS = ROOT / "metrics"
NUMERIC = [
    "n_items",
    "n_distinct_products",
    "n_distinct_sellers",
    "n_distinct_categories",
    "item_revenue",
    "freight_total",
    "freight_share",
    "average_item_price",
    "maximum_item_price",
    "distance_km",
    "distinct_seller_states",
    "total_weight_g",
    "total_volume_cm3",
    "mean_photos_qty",
    "mean_description_length",
    "items_missing_weight",
    "items_missing_volume",
    "items_missing_photos",
    "items_missing_description",
    "static_metadata_missing_items",
    "purchase_hour",
    "purchase_day_of_week",
    "purchase_month",
    "purchase_quarter",
    "days_to_next_weekend",
    "estimated_delivery_days",
    "estimated_delivery_day_of_week",
    "global_prior_completed_order_count",
    "global_historical_late_rate",
    "seller_prior_order_count",
    "seller_completed_order_count",
    "seller_historical_late_rate",
    "seller_max_historical_late_rate",
    "seller_average_delivery_days",
    "seller_average_delay_days",
    "seller_late_rate_last_30d",
    "seller_late_rate_last_90d",
    "seller_completed_orders_last_30d",
    "seller_completed_orders_last_90d",
    "seller_experience_days",
    "sellers_without_prior_completed_history",
    "route_prior_order_count",
    "route_average_delay_days",
    "route_late_rate_last_30d",
    "route_late_rate_last_90d",
    "route_prior_completed_orders",
    "route_historical_late_rate",
    "route_average_delivery_days",
]
CATEGORICAL = [
    "primary_category",
    "customer_state",
    "primary_seller_state",
    "customer_region",
    "seller_region",
]
BOOLEAN = [
    "multi_seller_order",
    "multi_item_order",
    "same_state",
    "distance_missing",
    "all_sellers_same_state_as_customer",
    "is_weekend",
    "is_month_start",
    "is_month_end",
    "is_brazil_holiday",
    "is_black_friday",
    "estimated_delivery_is_weekend",
    "seller_cold_start",
    "route_cold_start",
]


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _native(value):
    if isinstance(value, dict):
        return {str(k): _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value):
        return None
    return value


def _report_serialization_preflight():
    sample = classification_metrics([0, 1], [0.1, 0.9])
    sample["slices"] = _slice_metrics(
        pd.DataFrame(
            {
                "customer_state": ["SP", "SP"],
                "seller_state": ["SP", "SP"],
                "multi_seller_order": False,
                "seller_cold_start": True,
                "distance_km": 0.0,
                "item_revenue": 1.0,
                "estimated_delivery_days": 2.0,
                "primary_category": "a",
                "label_late": [0, 1],
                "late_probability": [0.1, 0.9],
            }
        ),
        0.5,
    )
    json.dumps(_native(sample), allow_nan=False)


def _preprocessor(columns, scale, dense=False):
    numeric = [column for column in NUMERIC + BOOLEAN if column in columns]
    categorical = [column for column in CATEGORICAL if column in columns]
    num_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler(with_mean=False)))
    transformers = [("numeric", Pipeline(num_steps), numeric)]
    if categorical:
        cat = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        min_frequency=DELAY_PARAMS["encoder_min_frequency"],
                        sparse_output=not dense,
                    ),
                ),
            ]
        )
        transformers.append(("categorical", cat, categorical))
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0 if dense else 0.3)


def _pipeline(name, columns, params):
    params = dict(params)
    random_state = int(params.get("random_state", DELAY_PARAMS["random_state"]))
    if name == "Dummy":
        from sklearn.dummy import DummyClassifier

        classifier = DummyClassifier(strategy="prior")
        scale = False
    elif name == "XGBoost":
        from xgboost import XGBClassifier

        classifier = XGBClassifier(**params, random_state=random_state)
        scale = False
    elif name == "LogisticRegression":
        classifier = LogisticRegression(
            C=float(params.get("C", 1.0)),
            class_weight="balanced",
            max_iter=DELAY_PARAMS["max_iter"],
            random_state=random_state,
            solver="liblinear",
        )
        scale = True
    elif name == "RandomForest":
        classifier = RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 200)),
            max_depth=int(params.get("max_depth", 8)),
            min_samples_leaf=int(params.get("min_samples_leaf", 20)),
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        )
        scale = False
    elif name == "HistGradientBoosting":
        classifier = HistGradientBoostingClassifier(
            **params,
            early_stopping=False,
            class_weight="balanced",
            random_state=random_state,
        )
        scale = False
    elif name == "LightGBM":
        from lightgbm import LGBMClassifier

        classifier = LGBMClassifier(
            n_estimators=int(params.get("n_estimators", 200)),
            num_leaves=int(params.get("num_leaves", 15)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            class_weight="balanced",
            verbosity=-1,
            n_jobs=-1,
            random_state=random_state,
        )
        scale = False
    else:
        raise ValueError(f"Unsupported classifier {name}")
    return Pipeline(
        [
            ("preprocess", _preprocessor(columns, scale, dense=name == "HistGradientBoosting")),
            ("classifier", classifier),
        ]
    )


class DeliveryDelayModel:
    """Pickle-stable wrapper around the frozen feature pipeline and calibrated classifier."""

    def __init__(self, pipeline, calibrator, allowlist, threshold, band_thresholds, metadata):
        self.pipeline = pipeline
        self.calibrator = calibrator
        self.predictor_allowlist = list(allowlist)
        self.decision_threshold = float(threshold)
        self.risk_band_thresholds = dict(band_thresholds)
        self.metadata = dict(metadata)
        self.expected_input_schema = {name: "numeric_or_categorical" for name in allowlist}

    def _frame(self, frame):
        missing = set(self.predictor_allowlist) - set(frame.columns)
        if missing:
            raise ValueError(f"Missing predictor columns: {sorted(missing)}")
        if set(self.predictor_allowlist) - set(PREDICTOR_ALLOWLIST):
            raise ValueError("Unapproved delay predictor")
        return frame.loc[:, self.predictor_allowlist]

    def predict_proba(self, frame):
        raw = self.pipeline.predict_proba(self._frame(frame))[:, 1]
        calibrated = (
            self.calibrator.predict(raw)
            if hasattr(self.calibrator, "X_thresholds_")
            else self.calibrator.predict_proba(raw.reshape(-1, 1))[:, 1]
        )
        probability = np.asarray(calibrated, dtype=float)
        if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
            raise ValueError("Predicted probabilities must be finite and within [0, 1]")
        return probability

    def predict(self, frame):
        return (self.predict_proba(frame) >= self.decision_threshold).astype(int)

    def assign_risk_band(self, frame):
        probability = self.predict_proba(frame)
        return assign_bands(
            probability,
            self.risk_band_thresholds["low_medium"],
            self.risk_band_thresholds["medium_high"],
        )

    def score(self, frame):
        result = frame[
            [c for c in ["order_id", "customer_unique_id", "purchase_ts"] if c in frame]
        ].copy()
        result["late_probability"] = self.predict_proba(frame)
        result["risk_band"] = assign_bands(
            result.late_probability,
            self.risk_band_thresholds["low_medium"],
            self.risk_band_thresholds["medium_high"],
        )
        result["predicted_late"] = (result.late_probability >= self.decision_threshold).astype(int)
        result["selected_model"] = self.metadata["selected_model"]
        result["model_hash"] = self.metadata.get("model_hash", "")
        return result


# `python -m src.delay` otherwise pickles the class as `__main__`, which is not import-stable.
DeliveryDelayModel.__module__ = "src.delay"
sys.modules.setdefault("src.delay", sys.modules[__name__])


def _select_columns(feature_group):
    groups = {
        "A": set(NUMERIC[:9] + CATEGORICAL[:1] + BOOLEAN[:2]),
        "B": set(NUMERIC[:11] + NUMERIC[20:25] + CATEGORICAL + BOOLEAN[:10]),
        "without_geography": set(PREDICTOR_ALLOWLIST)
        - set(
            NUMERIC[9:11]
            + CATEGORICAL[1:]
            + BOOLEAN[2:5]
            + [c for c in PREDICTOR_ALLOWLIST if c.startswith("route_")]
        ),
        "without_seller_history": {
            c
            for c in PREDICTOR_ALLOWLIST
            if not c.startswith(("seller_", "sellers_")) or c == "seller_region"
        },
        "C": set(PREDICTOR_ALLOWLIST)
        - {
            "estimated_delivery_days",
            "estimated_delivery_day_of_week",
            "estimated_delivery_is_weekend",
        },
        "D": set(PREDICTOR_ALLOWLIST),
    }
    return [column for column in PREDICTOR_ALLOWLIST if column in groups[feature_group]]


def _model_candidates():
    params = DELAY_PARAMS
    candidates = [("Dummy", None)]
    candidates.extend(("LogisticRegression", {"C": c}) for c in params["logistic_c_values"])
    candidates.extend(("RandomForest", grid) for grid in params["random_forest_grid"])
    candidates.extend(("HistGradientBoosting", grid) for grid in params["hist_gradient_grid"])
    try:
        import lightgbm  # noqa: F401

        candidates.extend(("LightGBM", grid) for grid in params["lightgbm_grid"])
    except ImportError:
        pass
    try:
        import xgboost  # noqa: F401

        candidates.extend(("XGBoost", grid) for grid in params["xgboost_grid"])
    except ImportError:
        pass
    return candidates


def _temporal_oof(candidate_name, params, columns, train_rows):
    predictions = pd.Series(index=train_rows.index, dtype=float)
    folds = DELAY_PARAMS.get("history_validation_folds", [])
    fold_id = pd.Series(-1, index=train_rows.index)
    for idx, fold in enumerate(folds):
        fit_end = pd.Timestamp(fold["fit_end"]) + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
        eval_start = pd.Timestamp(fold["eval_start"])
        eval_end = (
            pd.Timestamp(fold["eval_end"]) + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
        )
        fit_rows = train_rows.loc[
            train_rows.purchase_ts.le(fit_end) & train_rows.label_available_ts.lt(eval_start)
        ]
        eval_rows = train_rows.loc[
            train_rows.purchase_ts.ge(eval_start) & train_rows.purchase_ts.le(eval_end)
        ]
        if (
            len(fit_rows) < DELAY_PARAMS["min_fold_rows"]
            or eval_rows.empty
            or fit_rows.label_late.nunique() < 2
        ):
            continue
        estimator = _pipeline(candidate_name, columns, params)
        estimator.fit(fit_rows[columns], fit_rows.label_late.astype(int))
        if fit_end >= eval_start or fold_id.loc[eval_rows.index].ge(0).any():
            raise ValueError("Overlapping development folds")
        fold_id.loc[eval_rows.index] = idx
        predictions.loc[eval_rows.index] = estimator.predict_proba(eval_rows[columns])[:, 1]
    valid = predictions.notna()
    return (
        predictions.loc[valid].to_numpy(),
        train_rows.loc[valid, "label_late"].astype(int).to_numpy(),
        fold_id.loc[valid].to_numpy(),
        train_rows.loc[valid, "label_available_ts"].to_numpy(),
    )


def _train_frame():
    path = OUT / "order_features_all.parquet"
    if not path.is_file():
        raise FileNotFoundError("Run `python -m src.delay build` first")
    return pd.read_parquet(path)


def _fit_sigmoid(probability, target, folds):
    """Estimate a within-fold slope, then match pooled development prevalence."""
    from scipy.optimize import brentq
    from scipy.special import expit

    # Each expanding fit has its own raw score scale and base rate. Comparing
    # scores across fits can reverse the direction of the pooled association.
    indicators = pd.get_dummies(folds, dtype=float).to_numpy()
    fixed_effects = LogisticRegression(
        C=DELAY_PARAMS["platt_c"], fit_intercept=False, max_iter=DELAY_PARAMS["max_iter"]
    ).fit(np.column_stack([probability, indicators]), target)
    slope = max(0.0, float(fixed_effects.coef_[0, 0]))
    intercept = brentq(
        lambda b: expit(slope * probability + b).mean() - target.mean(),
        -100 - slope,
        100,
    )
    # Package the one-input sigmoid without requiring a fold ID at serving time.
    sigmoid = LogisticRegression()
    sigmoid.classes_ = np.array([0, 1])
    sigmoid.n_features_in_ = 1
    sigmoid.coef_ = np.array([[slope]])
    sigmoid.intercept_ = np.array([intercept])
    return sigmoid


def train():
    OUT.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "model_manifest.json"
    if MODEL_PATH.is_file() and manifest_path.is_file():
        prior_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if prior_manifest.get("model_hash") != _sha(MODEL_PATH):
            raise RuntimeError("Model hash mismatch")
        if not prior_manifest.get("mlflow_champion_version"):
            return _resume_training_artifacts()
        try:
            _verify_fresh_import(pd.DataFrame())
        except subprocess.CalledProcessError:
            return _resume_training_artifacts()
    feature_dir = OUT
    train_rows = pd.read_parquet(feature_dir / "order_features_train.parquet").sort_values(
        "purchase_ts"
    )
    val_rows = pd.read_parquet(feature_dir / "order_features_val.parquet")
    y_train = train_rows.label_late.astype(int).to_numpy()
    y_val = val_rows.label_late.astype(int).to_numpy()
    results = []
    candidate_probabilities = {}
    best = None
    start_columns = _select_columns("D")
    for name, params in _model_candidates():
        print("Fitting", name, params, flush=True)
        candidate = _pipeline(name, start_columns, params or {})
        try:
            candidate.fit(train_rows[start_columns], y_train)
            p = candidate.predict_proba(val_rows[start_columns])[:, 1]
            metric = classification_metrics(y_val, p)
        except (ValueError, MemoryError) as exc:
            results.append({"model": name, "params": params, "error": str(exc)})
            continue
        results.append({"model": name, "params": params, **metric})
        candidate_probabilities[f"{name}|{json.dumps(params, sort_keys=True)}"] = p
        if best is None or metric["average_precision"] > best["metric"]["average_precision"]:
            best = {
                "model": name,
                "params": params or {},
                "pipeline": candidate,
                "metric": metric,
                "validation_probability": p,
                "columns": start_columns,
            }
    if best is None:
        raise RuntimeError("No delay model completed validation")
    # Calibrators are fit on expanding-window out-of-fold training predictions.
    raw = best["validation_probability"]
    oof_probability, oof_target, fold_ids, available = _temporal_oof(
        best["model"], best["params"], best["columns"], train_rows
    )
    from sklearn.isotonic import IsotonicRegression

    checks = []
    for idx in np.unique(fold_ids)[1:][-DELAY_PARAMS["calibration_folds"] :]:
        start = DELAY_PARAMS["history_validation_folds"][idx]["eval_start"]
        fit = (fold_ids < idx) & (available < np.datetime64(start))
        check = fold_ids == idx
        sigmoid_check = _fit_sigmoid(oof_probability[fit], oof_target[fit], fold_ids[fit])
        isotonic_check = IsotonicRegression(out_of_bounds="clip").fit(
            oof_probability[fit], oof_target[fit]
        )
        sig = sigmoid_check.predict_proba(oof_probability[check, None])[:, 1]
        iso = isotonic_check.predict(oof_probability[check])
        checks.append(
            {
                "start": start,
                "fit": int(fit.sum()),
                "n": int(check.sum()),
                "sigmoid": float(np.mean((sig - oof_target[check]) ** 2)),
                "isotonic": float(np.mean((iso - oof_target[check]) ** 2)),
            }
        )
    if len(checks) != DELAY_PARAMS["calibration_folds"]:
        raise ValueError("Insufficient temporal calibration folds")
    holdout_brier_sigmoid = np.mean([r["sigmoid"] for r in checks])
    holdout_brier_isotonic = np.mean([r["isotonic"] for r in checks])
    calibration = (
        "isotonic"
        if holdout_brier_isotonic
        < holdout_brier_sigmoid * (1 - DELAY_PARAMS["isotonic_min_relative_brier_gain"])
        else "sigmoid"
    )
    sigmoid = _fit_sigmoid(oof_probability, oof_target, fold_ids)
    isotonic = IsotonicRegression(out_of_bounds="clip").fit(oof_probability, oof_target)
    p_sig = sigmoid.predict_proba(raw.reshape(-1, 1))[:, 1]
    p_iso = isotonic.predict(raw)
    brier_before = float(np.mean((raw - y_val) ** 2))
    brier_sig = float(np.mean((p_sig - y_val) ** 2))
    brier_iso = float(np.mean((p_iso - y_val) ** 2))
    oof_brier_sig = holdout_brier_sigmoid
    oof_brier_iso = holdout_brier_isotonic
    calibrator = isotonic if calibration == "isotonic" else sigmoid
    calibrated_val = p_iso if calibration == "isotonic" else p_sig
    policy = select_profit_policy(
        y_val,
        calibrated_val,
        DELAY_PARAMS["intervention_cost_brl"],
        DELAY_PARAMS["estimated_avoidable_loss_brl"],
        DELAY_PARAMS["assumed_intervention_effectiveness"],
        DELAY_PARAMS["operational_capacity_share"],
    )
    bands = {
        "low_medium": float(np.quantile(calibrated_val, DELAY_PARAMS["band_quantiles"][0])),
        "medium_high": float(np.quantile(calibrated_val, DELAY_PARAMS["band_quantiles"][1])),
    }
    logistic_results = [
        r for r in results if r.get("model") == "LogisticRegression" and "error" not in r
    ]
    paired_verdict = None
    if logistic_results:
        logistic_row = max(logistic_results, key=lambda row: row["average_precision"])
        logistic_key = f"LogisticRegression|{json.dumps(logistic_row['params'], sort_keys=True)}"
        logistic_probability = candidate_probabilities[logistic_key]
        paired_verdict = paired_block_bootstrap_verdict(
            y_val,
            calibrated_val,
            logistic_probability,
            val_rows.purchase_ts,
            n_bootstrap=DELAY_PARAMS["bootstrap_n"],
            block_days=DELAY_PARAMS["bootstrap_block_days"],
        )
    ablations = {}
    ablation_params = {"C": float(best["params"].get("C", 1.0))}
    for feature_group in ("A", "B", "C", "D", "without_geography", "without_seller_history"):
        columns = _select_columns(feature_group)
        estimator = _pipeline("LogisticRegression", columns, ablation_params)
        estimator.fit(train_rows[columns], y_train)
        ablation_probability = estimator.predict_proba(val_rows[columns])[:, 1]
        ablations[feature_group] = {
            "feature_count": len(columns),
            "validation_metrics": classification_metrics(y_val, ablation_probability),
        }
    manifest = {
        "feature_settings": {
            k: DELAY_PARAMS[k]
            for k in (
                "seller_history_windows_days",
                "seller_smoothing_alpha",
                "cold_start_global_late_rate",
            )
        },
        "evaluation_status": "Development only. July closed after retracted v1.",
        "calibration_folds": checks,
        "selected_model": best["model"],
        "model_params": best["params"],
        "feature_group": "D",
        "predictor_allowlist": best["columns"],
        "calibration": calibration,
        "sigmoid_within_fold_slope": float(sigmoid.coef_[0, 0]),
        "calibration_brier": {
            "validation_before": brier_before,
            "validation_sigmoid": brier_sig,
            "validation_isotonic": brier_iso,
            "cross_fitted_sigmoid": oof_brier_sig,
            "cross_fitted_isotonic": oof_brier_iso,
        },
        "threshold_policy": policy,
        "risk_band_thresholds": bands,
        "validation_metrics": classification_metrics(
            y_val, calibrated_val, policy.get("threshold", float("inf"))
        ),
        "validation_pr_auc_ci": block_bootstrap_ci(
            y_val,
            calibrated_val,
            val_rows.purchase_ts,
            n_bootstrap=DELAY_PARAMS["bootstrap_n"],
            block_days=DELAY_PARAMS["bootstrap_block_days"],
        ),
        "paired_bootstrap_vs_logistic": paired_verdict,
        "feature_group_ablations": ablations,
        "feature_count": len(best["columns"]),
        "training_data_hash": hashlib.sha256(
            (
                _sha(feature_dir / "order_features_train.parquet")
                + _sha(feature_dir / "order_features_val.parquet")
            ).encode("utf-8")
        ).hexdigest(),
        "model_candidates": results,
        "split_dates": {
            key: DELAY_PARAMS[key]
            for key in [
                "train_end",
                "validation_start",
                "validation_end",
                "test_start",
                "test_end",
                "observation_cutoff",
            ]
        },
        "created_from": "validation only; no further test inference",
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model = DeliveryDelayModel(
        best["pipeline"],
        calibrator,
        best["columns"],
        policy.get("threshold", float("inf")),
        bands,
        manifest,
    )
    joblib.dump(model, MODEL_PATH)
    manifest["model_hash"] = _sha(MODEL_PATH)
    (OUT / "model_manifest.json").write_text(
        json.dumps(_native(manifest), indent=2, allow_nan=False) + "\n"
    )
    val_out = val_rows[["order_id", "customer_unique_id", "purchase_ts", "label_late"]].copy()
    val_out["raw_probability"] = raw
    val_out["late_probability"] = calibrated_val
    val_out["selected_model"] = best["model"]
    from .delay_reporting import validate_predictions

    validate_predictions(val_out)
    val_out.to_parquet(OUT / "validation_predictions.parquet", index=False)
    (METRICS / "delay_validation.json").write_text(
        json.dumps(_native(manifest["validation_metrics"]), indent=2, allow_nan=False) + "\n"
    )
    (METRICS / "delay.json").write_text(
        json.dumps(_native(manifest["validation_metrics"]), indent=2, allow_nan=False) + "\n"
    )
    _verify_fresh_import(val_rows)
    manifest.update(_register_mlflow_model(model, manifest))
    (OUT / "model_manifest.json").write_text(
        json.dumps(_native(manifest), indent=2, allow_nan=False) + "\n"
    )
    return model


def _resume_training_artifacts():
    """Finish serialization/report artifacts for an already-fitted frozen model."""
    model = joblib.load(MODEL_PATH)
    manifest = json.loads((OUT / "model_manifest.json").read_text())
    val_rows = pd.read_parquet(OUT / "order_features_val.parquet")
    _verify_fresh_import(val_rows)
    manifest.update(_register_mlflow_model(model, manifest))
    (OUT / "model_manifest.json").write_text(
        json.dumps(_native(manifest), indent=2, allow_nan=False) + "\n"
    )
    return model


def _verify_fresh_import(validation_rows):
    snippet = (
        "import joblib, pandas as pd; from pathlib import Path; "
        "m=joblib.load(r'models/delay_pipeline.joblib'); "
        "p=Path('data/processed/delay')/'order_features_val.parquet'; "
        "d=pd.read_parquet(p).head(4); "
        "p=m.predict_proba(d); "
        "assert len(p)==len(d) and ((p>=0)&(p<=1)).all()"
    )
    subprocess.run([sys.executable, "-c", snippet], cwd=ROOT, check=True)


def _register_mlflow_model(model, manifest):
    import mlflow
    import mlflow.sklearn

    from .tracking import (
        log_metrics_safe,
        log_params_flat,
        promote_to_champion,
        register_model,
        start_run,
    )

    mlflow.set_tracking_uri(PARAMS["mlflow"]["tracking_uri"])
    for index, candidate in enumerate(manifest["model_candidates"]):
        with start_run("delay", f"delay_{index}_{candidate['model']}"):
            log_params_flat(
                {
                    "model": candidate["model"],
                    "params": candidate["params"],
                    "split": manifest["split_dates"],
                }
            )
            log_metrics_safe(candidate)
            mlflow.log_dict(candidate, "validation.json")
    with start_run("delay", "delay_champion_validation"):
        log_params_flat({"delay": DELAY_PARAMS})
        log_metrics_safe(manifest["validation_metrics"])
        mlflow.log_metric(
            "validation_average_precision", manifest["validation_metrics"]["average_precision"]
        )
        mlflow.log_metric("validation_brier", manifest["validation_metrics"]["brier"])
        log_metrics_safe(manifest["calibration_brier"])
        mlflow.log_dict(manifest, "model_manifest.json")
        mlflow.sklearn.log_model(
            model,
            artifact_path="delivery_delay_model",
            # Trust only this locally trained sklearn tree type and wrapper.
            skops_trusted_types=[
                "src.delay.DeliveryDelayModel",
                "numpy.dtype",
                "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
            ],
        )
        run_id = mlflow.active_run().info.run_id
    loaded = mlflow.sklearn.load_model(f"runs:/{run_id}/delivery_delay_model")
    sample = pd.read_parquet(OUT / "order_features_val.parquet").head(4)
    probabilities = loaded.predict_proba(sample)
    if len(probabilities) != len(sample) or not np.isfinite(probabilities).all():
        raise RuntimeError("Registered MLflow model failed fresh-process prediction verification")
    version = register_model(
        run_id, "delivery_delay_model", "delivery_delay_model", alias="challenger"
    )
    promote_to_champion("delivery_delay_model", version.version)
    return {
        "mlflow_run_id": run_id,
        "mlflow_model_name": "delivery_delay_model",
        "mlflow_champion_version": str(version.version),
    }


def final_test_evaluation():
    if CHECKPOINT.exists() or TEST_PATH.exists() or (OUT / "evaluation_manifest.json").exists():
        raise RuntimeError("Test evaluation checkpoint exists; refusing to rerun test inference")
    _report_serialization_preflight()
    frame = _train_frame()
    model = joblib.load(MODEL_PATH)
    model_hash = json.loads((OUT / "model_manifest.json").read_text(encoding="utf-8"))["model_hash"]
    test = frame.loc[frame.split.eq("test") & frame.label_eligible].copy()
    # Freeze prediction payload and guard before calculating test metrics or producing reports.
    if model_hash != _sha(MODEL_PATH):
        raise RuntimeError("Frozen model hash mismatch")
    with CHECKPOINT.open("x") as guard:
        json.dump({"status": "started", "model_hash": model_hash}, guard)
    probability = model.predict_proba(test[model.predictor_allowlist])
    output = test[["order_id", "customer_unique_id", "purchase_ts", "label_late"]].copy()
    output["late_probability"] = probability
    output["risk_band"] = assign_bands(
        probability,
        model.risk_band_thresholds["low_medium"],
        model.risk_band_thresholds["medium_high"],
    )
    output["predicted_late"] = (probability >= model.decision_threshold).astype(int)
    output["selected_model"] = model.metadata["selected_model"]
    output["model_hash"] = model_hash
    for source, target in (
        ("customer_state", "customer_state"),
        ("primary_seller_state", "seller_state"),
        ("distance_km", "distance_km"),
        ("multi_seller_order", "multi_seller_order"),
        ("seller_cold_start", "seller_cold_start"),
        ("primary_category", "primary_category"),
        ("estimated_delivery_days", "estimated_delivery_days"),
        ("item_revenue", "item_revenue"),
    ):
        output[target] = test[source].to_numpy()
    output["recommended_action"] = np.select(
        [
            output.risk_band.eq("high") & output.multi_seller_order,
            output.risk_band.eq("high"),
            output.risk_band.eq("medium"),
        ],
        ["prioritize coordination", "proactive logistics review", "monitor fulfillment progress"],
        default="normal processing",
    )
    OUT.mkdir(parents=True, exist_ok=True)
    pending = TEST_PATH.with_suffix(".tmp")
    output.to_parquet(pending, index=False)
    pending.replace(TEST_PATH)
    manifest = {
        "threshold": _native(model.decision_threshold),
        "model_hash": model_hash,
        "test_predictions_hash": _sha(TEST_PATH),
        "rows": int(len(output)),
        "test_evaluation_count": 1,
        "test_metrics": None,
        "frozen_model": True,
    }
    (OUT / "evaluation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    CHECKPOINT.write_text(json.dumps(manifest, indent=2) + "\n")
    return output


def report():
    from .delay_reporting import report_saved

    return report_saved()


def score():
    from .delay_reporting import score_development

    return score_development()


def _slice_metrics(frame, threshold):
    work = frame.copy()
    work["state_relation"] = np.where(
        work.customer_state.eq(work.seller_state), "same_state", "inter_state"
    )
    work["distance_bucket"] = (
        pd.cut(
            work.distance_km,
            [-np.inf, 100, 500, 1000, np.inf],
            labels=["<=100 km", "100-500 km", "500-1000 km", ">1000 km"],
        )
        .astype("string")
        .fillna("missing")
    )
    work["seller_group"] = np.where(work.multi_seller_order, "multi_seller", "single_seller")
    work["seller_history"] = np.where(work.seller_cold_start, "new", "established")
    work["promise_window"] = (
        pd.cut(
            work.estimated_delivery_days,
            [-np.inf, 7, 14, np.inf],
            labels=["<=7 days", "8-14 days", ">14 days"],
        )
        .astype("string")
        .fillna("missing")
    )
    work["order_value"] = (
        pd.cut(
            work.item_revenue,
            [-np.inf, 100, 500, np.inf],
            labels=["<=BRL100", "BRL100-500", ">BRL500"],
        )
        .astype("string")
        .fillna("missing")
    )
    groups = [
        "state_relation",
        "distance_bucket",
        "seller_group",
        "seller_history",
        "customer_state",
        "primary_category",
        "promise_window",
        "order_value",
    ]
    results = {}
    for dimension in groups:
        for value, subset in work.groupby(dimension, observed=True, dropna=False):
            y = subset.label_late.astype(int)
            metric = classification_metrics(y, subset.late_probability, threshold)
            key = f"{dimension}={value}"
            results[key] = {
                "n": int(len(subset)),
                "positives": int(y.sum()),
                "late_rate": float(y.mean()) if len(y) else None,
                "mean_probability": float(subset.late_probability.mean()),
                "average_precision": metric["average_precision"],
                "roc_auc": metric["roc_auc"],
                "brier": metric["brier"],
                "precision": metric["precision"],
                "recall": metric["recall"],
                "unreliable_fewer_than_30_positives": bool(
                    y.sum() < DELAY_PARAMS["min_slice_positives"]
                ),
            }
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "train", "evaluate", "score", "report"])
    args = parser.parse_args(argv)
    if args.command == "build":
        build_and_save()
    elif args.command == "train":
        train()
    elif args.command == "evaluate":
        final_test_evaluation()
    elif args.command == "score":
        score()
    else:
        report()


if __name__ == "__main__":
    main()
