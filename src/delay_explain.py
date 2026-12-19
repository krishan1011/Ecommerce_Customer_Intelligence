"""Generate development explanations separately from the read-only notebook."""

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .delay import MODEL_PATH, OUT, _pipeline
from .delay_reporting import CFG, _development_rows, _write


def explain():
    import shap

    frame, manifest, _ = _development_rows()
    model = joblib.load(MODEL_PATH)
    train = pd.read_parquet(OUT / "order_features_train.parquet").sort_values("purchase_ts")
    validation = pd.read_parquet(OUT / "order_features_val.parquet").set_index("order_id")
    cols = model.predictor_allowlist
    x = validation.loc[frame.order_id, cols]
    y = frame.label_late.astype(int)
    rng = np.random.default_rng(CFG["random_state"])

    def candidate(name):
        if name == manifest["selected_model"]:
            return model.pipeline
        best = max(
            (r for r in manifest["model_candidates"] if r["model"] == name and "error" not in r),
            key=lambda r: r["average_precision"],
        )
        return _pipeline(name, cols, best["params"]).fit(train[cols], train.label_late.astype(int))

    logistic = candidate("LogisticRegression")
    coefficients = dict(zip(logistic[0].get_feature_names_out(), logistic[1].coef_[0]))
    tree = candidate("HistGradientBoosting")
    subset = x.sample(min(len(x), CFG["shap_rows"]), random_state=CFG["random_state"])
    values = shap.TreeExplainer(tree[1]).shap_values(tree[0].transform(subset))
    importance = dict(zip(tree[0].get_feature_names_out(), np.abs(values).mean(axis=0)))
    baseline = average_precision_score(y, frame.late_probability)
    permutation = {}
    examples = frame.groupby("risk_band").late_probability.idxmax()
    local = {band: {} for band in examples.index}
    shuffled = x.copy()
    for col in cols:
        losses = []
        for _ in range(CFG["permutation_repeats"]):
            shuffled[col] = rng.permutation(x[col].to_numpy())
            losses.append(baseline - average_precision_score(y, model.predict_proba(shuffled)))
        permutation[col] = np.mean(losses)
        shuffled[col] = x[col]
        # Hold every other input fixed and replace one feature with a training reference.
        rows = x.iloc[examples].copy()
        rows[col] = (
            train[col].median()
            if pd.api.types.is_numeric_dtype(train[col])
            and not pd.api.types.is_bool_dtype(train[col])
            else train[col].mode().iloc[0]
        )
        delta = frame.late_probability.iloc[examples].to_numpy() - model.predict_proba(rows)
        for band, change in zip(examples.index, delta):
            local[band][col] = change
    cases = {}
    for band, changes in local.items():
        idx = examples[band]
        top = sorted(changes, key=lambda k: abs(changes[k]), reverse=True)[:5]
        cases[band] = {
            "probability": frame.late_probability.iloc[idx],
            "differences": {k: changes[k] for k in top},
            "inputs": {k: x.iloc[idx][k] for k in top},
        }
    _write(
        "delay_explanations.json",
        {
            "model_hash": manifest["model_hash"],
            "logistic": coefficients,
            "hist_gradient_mean_abs_shap": importance,
            "permutation": permutation,
            "cases": cases,
        },
    )


if __name__ == "__main__":
    explain()
