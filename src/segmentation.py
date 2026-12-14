"""Leakage-safe customer segmentation for the unlabeled scoring snapshot."""

import argparse
import json
import re
import unicodedata

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .config import DATA_PROCESSED, PARAMS, ROOT
from .segmentation_model import CustomerSegmentationModel

NUMERIC_INPUTS = [
    "recency_days",
    "frequency",
    "monetary_total",
    "avg_review_score",
    "has_review",
    "late_delivery_share",
    "freight_share",
    "avg_installments",
]
SEGMENTATION_INPUTS = [*NUMERIC_INPUTS, "category_group"]
CATEGORY_GROUPS = (
    "home_furniture",
    "electronics_computers",
    "fashion_beauty_health",
    "sports_leisure_toys",
    "auto_tools_garden",
    "other",
)


def _normalize_category(value):
    value = "" if pd.isna(value) else str(value).strip().lower()
    value = unicodedata.normalize("NFKD", value)
    value = "".join(char for char in value if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]+", "_", value).strip("_")


def map_category_group(value):
    """Map translated Olist categories into stable coarse business groups."""
    category = _normalize_category(value)
    if not category:
        return "other"
    if any(token in category for token in ("bed_bath", "furniture", "home", "house", "kitchen")):
        return "home_furniture"
    if any(
        token in category
        for token in (
            "computer",
            "informatica",
            "electronics",
            "eletron",
            "telephony",
            "telefonia",
            "audio",
            "camera",
            "console",
            "appliance",
            "eletrodom",
            "tablets",
            "pc_gamer",
        )
    ):
        return "electronics_computers"
    if any(
        token in category
        for token in (
            "fashion",
            "fashio",
            "beauty",
            "health",
            "perfum",
            "watches",
            "fashion_bags",
            "luggage",
            "shoes",
            "clothes",
        )
    ):
        return "fashion_beauty_health"
    if any(
        token in category
        for token in ("sport", "toy", "toys", "leisure", "books", "music", "games")
    ):
        return "sports_leisure_toys"
    if any(
        token in category
        for token in (
            "auto",
            "tool",
            "garden",
            "construction",
            "agro",
            "security",
            "industry",
        )
    ):
        return "auto_tools_garden"
    return "other"


def build_category_map(categories):
    """Build an explicit map for categories present; unseen values map to other."""
    values = sorted(
        {_normalize_category(value) for value in categories if _normalize_category(value)}
    )
    return {value: map_category_group(value) for value in values}


def category_groups_for(values, category_map=None):
    mapping = category_map or {}
    normalized = values.map(_normalize_category)
    return normalized.map(mapping).fillna(normalized.map(map_category_group)).fillna("other")


def prepare_features(frame, category_map=None):
    missing = set(NUMERIC_INPUTS + ["top_category"]) - set(frame.columns)
    if missing:
        raise ValueError(f"Segmentation input is missing columns: {sorted(missing)}")
    output = frame[NUMERIC_INPUTS].copy()
    output["has_review"] = output["has_review"].fillna(False).astype(float)
    output["category_group"] = category_groups_for(frame["top_category"], category_map)
    return output[SEGMENTATION_INPUTS]


def build_preprocessor(include_category=True):
    money = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    transformers = [
        ("money", money, ["monetary_total"]),
        ("numeric", numeric, [name for name in NUMERIC_INPUTS if name != "monetary_total"]),
    ]
    if include_category:
        transformers.append(
            (
                "category",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["category_group"],
            )
        )
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)


def make_pipeline(n_clusters, *, include_category, seed, n_init):
    return Pipeline(
        [
            ("preprocessor", build_preprocessor(include_category)),
            (
                "clusterer",
                KMeans(n_clusters=n_clusters, n_init=n_init, random_state=seed),
            ),
        ]
    )


def stability_ari(
    values,
    n_clusters,
    *,
    seed,
    seed_repeats=5,
    bootstrap_repeats=5,
    bootstrap_fraction=0.8,
    n_init=5,
    estimator="kmeans",
    gmm_params=None,
):
    """Compare seeded and bootstrap fits on a shared reference sample."""
    values = np.asarray(values, dtype=float)
    count = len(values)
    if count < max(20, n_clusters * 4):
        raise ValueError("Not enough rows for stability estimation")
    eval_count = min(5000, count)
    eval_indices = np.linspace(0, count - 1, eval_count, dtype=int)
    reference_x = values[eval_indices]

    def fit(data, random_state):
        if estimator == "gmm":
            return GaussianMixture(
                n_components=n_clusters,
                random_state=random_state,
                n_init=(gmm_params or {}).get("n_init", 1),
                max_iter=(gmm_params or {}).get("max_iter", 100),
                reg_covar=1e-6,
            ).fit(data)
        return KMeans(
            n_clusters=n_clusters,
            n_init=n_init,
            random_state=random_state,
        ).fit(data)

    reference = fit(values, seed)
    reference_labels = reference.predict(reference_x)
    scores = []
    for index in range(seed_repeats):
        candidate = fit(values, seed + index + 1)
        scores.append(adjusted_rand_score(reference_labels, candidate.predict(reference_x)))

    rng = np.random.default_rng(seed)
    sample_count = max(n_clusters * 10, int(round(count * bootstrap_fraction)))
    for index in range(bootstrap_repeats):
        sample_indices = rng.integers(0, count, size=sample_count)
        candidate = fit(values[sample_indices], seed + 100 + index)
        scores.append(adjusted_rand_score(reference_labels, candidate.predict(reference_x)))
    return {"mean_ari": float(np.mean(scores)), "scores": [float(value) for value in scores]}


def evaluate_k_range(values, *, config, seed):
    values = np.asarray(values, dtype=float)
    rows = []
    for n_clusters in config["k_range"]:
        model = KMeans(
            n_clusters=n_clusters,
            n_init=config["final_n_init"],
            random_state=seed,
        ).fit(values)
        stability = stability_ari(
            values,
            n_clusters,
            seed=seed,
            seed_repeats=config["stability_seed_repeats"],
            bootstrap_repeats=config["stability_bootstrap_repeats"],
            bootstrap_fraction=config["stability_bootstrap_fraction"],
            n_init=config["stability_n_init"],
        )
        rows.append(
            {
                "k": int(n_clusters),
                "inertia": float(model.inertia_),
                "silhouette": float(
                    silhouette_score(
                        values,
                        model.labels_,
                        sample_size=min(config["silhouette_sample_size"], len(values)),
                        random_state=seed,
                    )
                ),
                "davies_bouldin": float(davies_bouldin_score(values, model.labels_)),
                "stability_ari": stability["mean_ari"],
                "stability_seed_and_bootstrap": stability["scores"],
            }
        )
    return pd.DataFrame(rows)


def choose_k(metrics, min_stability=0.8, fallback_tolerance=0.02):
    """Choose best silhouette among stable k; otherwise largest near-best-stability k."""
    table = pd.DataFrame(metrics).copy()
    eligible = table.loc[table["stability_ari"] >= float(min_stability)]
    if not eligible.empty:
        chosen = eligible.sort_values(["silhouette", "k"], ascending=[False, True]).iloc[0]
        return int(chosen["k"]), "stability threshold met; maximum silhouette"
    max_stability = float(table["stability_ari"].max())
    near_best = table.loc[table["stability_ari"] >= max_stability - float(fallback_tolerance)]
    chosen = near_best.sort_values("k").iloc[-1]
    return int(chosen["k"]), "no k met minimum; largest k within fallback stability tolerance"


def compare_gmm(values, *, config, seed, kmeans_stability):
    values = np.asarray(values, dtype=float)
    rows = []
    for components in range(1, min(config["gmm_max_components"], 8) + 1):
        model = GaussianMixture(
            n_components=components,
            covariance_type="full",
            random_state=seed,
            n_init=config["gmm_n_init"],
            max_iter=config["gmm_max_iter"],
            reg_covar=1e-6,
        ).fit(values)
        rows.append({"components": components, "bic": float(model.bic(values))})
    table = pd.DataFrame(rows)
    best = table.sort_values("bic").iloc[0]
    one_component_bic = float(table.loc[table["components"] == 1, "bic"].iloc[0])
    best_components = int(best["components"])
    stability = stability_ari(
        values,
        best_components,
        seed=seed + 500,
        seed_repeats=config["stability_seed_repeats"],
        bootstrap_repeats=config["stability_bootstrap_repeats"],
        bootstrap_fraction=config["stability_bootstrap_fraction"],
        estimator="gmm",
        gmm_params={"n_init": 1, "max_iter": config["gmm_max_iter"]},
    )
    bic_improvement = one_component_bic - float(best["bic"])
    use_gmm = (
        best_components > 1
        and bic_improvement >= config["gmm_min_bic_improvement"]
        and stability["mean_ari"] >= kmeans_stability + config["gmm_min_stability_gain"]
    )
    return {
        "bic_table": table.to_dict(orient="records"),
        "chosen_components": best_components,
        "best_bic": float(best["bic"]),
        "bic_improvement_vs_single": float(bic_improvement),
        "stability_ari": stability["mean_ari"],
        "stability_repeats": stability["scores"],
        "criterion": (
            "Use GMM only if BIC improves by configured delta vs one component "
            "and stability exceeds selected KMeans by the configured gain."
        ),
        "selected": "gmm" if use_gmm else "kmeans",
    }


def rfm_labels(frame):
    """Tie-safe NTILE-style RFM scores with explicit one/two/three-plus frequency."""
    ordered = frame.sort_values("customer_unique_id", kind="stable").copy()

    def ntile(series, ascending):
        ranks = series.rank(method="first", ascending=ascending)
        scores = np.ceil(ranks * 5 / max(len(series), 1)).clip(1, 5).astype(int)
        return scores

    recency_score = ntile(ordered["recency_days"], ascending=True)
    monetary_score = ntile(ordered["monetary_total"], ascending=True)
    frequency = pd.to_numeric(ordered["frequency"], errors="coerce").fillna(1)
    frequency_bucket = np.select([frequency >= 3, frequency == 2], [3, 2], default=1)
    labels = np.select(
        [
            (frequency_bucket >= 3) & (recency_score >= 4) & (monetary_score >= 4),
            (frequency_bucket >= 2) & (recency_score >= 4),
            (recency_score <= 2) & (frequency_bucket == 1),
            recency_score <= 2,
            frequency_bucket >= 2,
        ],
        ["Champions", "Loyal", "Lost", "At risk", "Potential loyalists"],
        default="Recent one-time buyers",
    )
    return pd.Series(labels, index=ordered.index, name="rfm_label")


def cramers_v(table):
    from scipy.stats import chi2_contingency

    observed = np.asarray(table, dtype=float)
    if observed.size == 0 or min(observed.shape) <= 1 or observed.sum() == 0:
        return 0.0
    chi2 = chi2_contingency(observed, correction=False)[0]
    n = observed.sum()
    return float(np.sqrt(chi2 / (n * min(observed.shape[0] - 1, observed.shape[1] - 1))))


def _segment_names(profiles):
    overall_revenue_per_customer = profiles["revenue_total"].sum() / profiles["size"].sum()
    names, actions = {}, {}
    used = set()
    for _, row in profiles.sort_values("segment_id")[
        [
            "segment_id",
            "mean_frequency",
            "mean_recency_days",
            "mean_monetary_total",
            "mean_late_delivery_share",
            "revenue_total",
            "size",
            "category_group_mode",
        ]
    ].iterrows():
        segment_id = int(row["segment_id"])
        revenue_per_customer = row["revenue_total"] / max(row["size"], 1)
        if row["mean_late_delivery_share"] > profiles["mean_late_delivery_share"].quantile(0.75):
            name, action = (
                "Delivery recovery candidates",
                "Resolve delivery issues and review feedback before any promotional contact.",
            )
        elif (
            row["mean_frequency"] >= profiles["mean_frequency"].quantile(0.75)
            and revenue_per_customer >= overall_revenue_per_customer
        ):
            name, action = (
                "High-value repeaters",
                "Offer loyalty and replenishment benefits when expected profit is positive.",
            )
        elif (
            row["mean_recency_days"] >= profiles["mean_recency_days"].quantile(0.75)
            and row["mean_frequency"] <= profiles["mean_frequency"].median()
        ):
            name, action = (
                "Dormant low-engagement buyers",
                "Use low-cost win-back tests only when expected profit is positive.",
            )
        elif (
            row["mean_frequency"] >= profiles["mean_frequency"].median()
            and revenue_per_customer >= overall_revenue_per_customer
        ):
            name, action = (
                "Growing repeat customers",
                "Support repeat behavior with relevant category reminders.",
            )
        elif revenue_per_customer < overall_revenue_per_customer:
            name, action = (
                "Value-conscious customers",
                "Prefer low-cost service and cross-category discovery.",
            )
        else:
            name, action = (
                "Recent single-order customers",
                "Use low-cost onboarding and post-purchase service follow-up.",
            )
        if name in used:
            group_name = {
                "home_furniture": "home and furniture",
                "electronics_computers": "electronics",
                "fashion_beauty_health": "fashion and personal care",
                "sports_leisure_toys": "sports and leisure",
                "auto_tools_garden": "auto and garden",
                "other": "general merchandise",
            }.get(row["category_group_mode"], "general merchandise")
            name = f"{group_name.title()} {name.lower()}"
        used.add(name)
        names[segment_id], actions[segment_id] = name, action
    return names, actions


def profile_segments(frame, labels):
    data = frame.copy()
    data["segment_id"] = np.asarray(labels, dtype=int)
    grouped = data.groupby("segment_id", observed=True)
    profiles = grouped.agg(
        size=("customer_unique_id", "size"),
        revenue_total=("monetary_total", "sum"),
        mean_recency_days=("recency_days", "mean"),
        median_recency_days=("recency_days", "median"),
        mean_frequency=("frequency", "mean"),
        median_frequency=("frequency", "median"),
        mean_monetary_total=("monetary_total", "mean"),
        median_monetary_total=("monetary_total", "median"),
        mean_avg_review_score=("avg_review_score", "mean"),
        median_avg_review_score=("avg_review_score", "median"),
        mean_has_review=("has_review", "mean"),
        median_has_review=("has_review", "median"),
        mean_late_delivery_share=("late_delivery_share", "mean"),
        median_late_delivery_share=("late_delivery_share", "median"),
        mean_freight_share=("freight_share", "mean"),
        median_freight_share=("freight_share", "median"),
        mean_avg_installments=("avg_installments", "mean"),
        median_avg_installments=("avg_installments", "median"),
    ).reset_index()
    profiles["customer_share"] = profiles["size"] / profiles["size"].sum()
    profiles["revenue_share"] = profiles["revenue_total"] / profiles["revenue_total"].sum()
    modes = (
        grouped["category_group"]
        .agg(lambda values: values.mode().iloc[0])
        .rename("category_group_mode")
    )
    profiles = profiles.merge(modes, on="segment_id", how="left")
    names, actions = _segment_names(profiles)
    profiles["segment_name"] = profiles["segment_id"].map(names)
    profiles["recommended_action"] = profiles["segment_id"].map(actions)
    return profiles


def _write_personas(profiles, target):
    lines = [
        "# Customer segment personas",
        "",
        (
            "Segments are descriptive clusters from the 2018-09-01 scoring snapshot. "
            "Names summarize measured profiles; they are not causal labels."
        ),
        "",
        "| ID | Name | Size | Revenue share | Defining traits | Recommended action |",
        "|---:|---|---:|---:|---|---|",
    ]
    for _, row in profiles.sort_values("segment_id").iterrows():
        traits = (
            f"frequency {row['mean_frequency']:.2f}; recency {row['mean_recency_days']:.0f} days; "
            f"item revenue BRL {row['mean_monetary_total']:.2f}; "
            f"late share {row['mean_late_delivery_share']:.1%}; "
            f"common category group {row['category_group_mode']}"
        )
        lines.append(
            f"| {int(row['segment_id'])} | {row['segment_name']} | {int(row['size']):,} | "
            f"{row['revenue_share']:.1%} | {traits} | {row['recommended_action']} |"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_figures(sample_transformed, sample_labels, profiles, output_dir):
    import matplotlib.pyplot as plt
    import seaborn as sns

    output_dir.mkdir(parents=True, exist_ok=True)
    numeric_means = profiles.set_index("segment_id")[[f"mean_{name}" for name in NUMERIC_INPUTS]]
    numeric_means.columns = [name.removeprefix("mean_") for name in numeric_means.columns]
    scaled_means = (numeric_means - numeric_means.mean()) / numeric_means.std(ddof=0).replace(0, 1)
    plt.figure(figsize=(11, 6))
    sns.heatmap(scaled_means, cmap="vlag", center=0, annot=True, fmt=".1f")
    plt.title("Segment input means (standardized across segments)")
    plt.xlabel("Input feature")
    plt.ylabel("Segment ID")
    plt.tight_layout()
    heatmap_path = output_dir / "segments_standardized_means.png"
    plt.savefig(heatmap_path, dpi=150)
    plt.close()

    pca = PCA(n_components=2, random_state=PARAMS["common"]["random_state"])
    projection = pca.fit_transform(sample_transformed)
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        projection[:, 0], projection[:, 1], c=sample_labels, s=5, alpha=0.45, cmap="tab10"
    )
    plt.colorbar(scatter, label="Segment ID")
    plt.title("PCA projection for segment communication only")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    pca_path = output_dir / "segments_pca_communication.png"
    plt.savefig(pca_path, dpi=150)
    plt.close()
    return [heatmap_path, pca_path]


def _load_feature_rows(split, columns):
    path = DATA_PROCESSED / "features" / f"customer_features_{split}.parquet"
    return pd.read_parquet(path, columns=columns)


def run():
    import matplotlib.pyplot as plt

    from .tracking import log_artifact_if_exists, log_metrics_safe, log_params_flat, start_run
    from .validation import validate_table

    config = PARAMS["segmentation"]
    seed = PARAMS["common"]["random_state"]
    source_path = DATA_PROCESSED / "features" / "latest_customer_features.parquet"
    source = pd.read_parquet(source_path)
    if source["snapshot"].nunique() != 1:
        raise ValueError("The scoring feature file must contain exactly one snapshot date")
    snapshot = pd.to_datetime(source["snapshot"].iloc[0]).date().isoformat()
    category_map = build_category_map(source["top_category"])
    features = prepare_features(source, category_map)
    sample_size = min(int(config["sample_size"]), len(features))
    sample_indices = np.sort(
        np.random.default_rng(seed).choice(len(features), size=sample_size, replace=False)
    )
    sample_features = features.iloc[sample_indices].reset_index(drop=True)

    numeric_pipeline = make_pipeline(
        config["k_range"][0], include_category=False, seed=seed, n_init=config["final_n_init"]
    )
    numeric_values = numeric_pipeline.named_steps["preprocessor"].fit_transform(sample_features)
    k_table = evaluate_k_range(numeric_values, config=config, seed=seed)
    chosen_k, selection_reason = choose_k(
        k_table,
        min_stability=config["min_stability_ari"],
        fallback_tolerance=config["fallback_stability_tolerance"],
    )

    categorical_pipeline = make_pipeline(
        chosen_k, include_category=True, seed=seed, n_init=config["final_n_init"]
    )
    categorical_values = categorical_pipeline.named_steps["preprocessor"].fit_transform(
        sample_features
    )
    category_stability = stability_ari(
        categorical_values,
        chosen_k,
        seed=seed + 700,
        seed_repeats=config["stability_seed_repeats"],
        bootstrap_repeats=config["stability_bootstrap_repeats"],
        bootstrap_fraction=config["stability_bootstrap_fraction"],
        n_init=config["stability_n_init"],
    )
    numeric_stability = float(k_table.loc[k_table["k"] == chosen_k, "stability_ari"].iloc[0])
    include_category = (
        category_stability["mean_ari"] >= numeric_stability + config["category_stability_min_gain"]
    )
    selected_features = categorical_values if include_category else numeric_values
    selected_stability = category_stability["mean_ari"] if include_category else numeric_stability

    gmm = compare_gmm(
        selected_features,
        config=config,
        seed=seed,
        kmeans_stability=selected_stability,
    )
    model_type = gmm["selected"]
    if model_type == "gmm":
        final_estimator = GaussianMixture(
            n_components=gmm["chosen_components"],
            covariance_type="full",
            random_state=seed,
            n_init=config["gmm_n_init"],
            max_iter=config["gmm_max_iter"],
            reg_covar=1e-6,
        )
    else:
        final_estimator = KMeans(
            n_clusters=chosen_k, n_init=config["final_n_init"], random_state=seed
        )
    final_pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor(include_category)),
            ("clusterer", final_estimator),
        ]
    ).fit(sample_features, None)
    sample_labels = final_pipeline.predict(sample_features).astype(int)
    all_labels = final_pipeline.predict(features).astype(int)

    profile_source = source.copy()
    profile_source["category_group"] = features["category_group"].to_numpy()
    profiles = profile_segments(profile_source, all_labels)
    names = dict(zip(profiles["segment_id"].astype(int), profiles["segment_name"], strict=True))
    scorer = CustomerSegmentationModel(
        final_pipeline,
        category_map,
        names,
        {
            "snapshot": snapshot,
            "selected_k": chosen_k,
            "model_type": model_type,
            "include_category_onehot": include_category,
            "selection_reason": selection_reason,
            "scaler_fit_rows": sample_size,
        },
    )
    score_frame = pd.DataFrame(
        {
            "customer_unique_id": source["customer_unique_id"].astype(str),
            "segment_id": all_labels,
            "segment_name": pd.Series(all_labels).map(names).to_numpy(),
            "snapshot": pd.to_datetime(source["snapshot"]).to_numpy(),
        }
    )
    validate_table(score_frame, "customer_segments")
    segments_path = DATA_PROCESSED / "scores" / "customer_segments.parquet"
    segments_path.parent.mkdir(parents=True, exist_ok=True)
    score_frame.to_parquet(segments_path, index=False)
    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "segmentation.joblib"
    joblib.dump(scorer, model_path)

    validation_columns = [
        "customer_unique_id",
        "snapshot",
        "label_repeat",
        *NUMERIC_INPUTS,
        "top_category",
    ]
    validation = _load_feature_rows("val", validation_columns)
    validation_labels = scorer.predict(validation)
    validation_summary = (
        pd.DataFrame(
            {
                "segment_id": validation_labels,
                "label_repeat": validation["label_repeat"].astype(int).to_numpy(),
            }
        )
        .groupby("segment_id", observed=True)
        .agg(n=("label_repeat", "size"), positives=("label_repeat", "sum"))
        .reset_index()
    )
    validation_summary["repeat_rate"] = validation_summary["positives"] / validation_summary["n"]

    stability_columns = ["customer_unique_id", "snapshot", *NUMERIC_INPUTS, "top_category"]
    later = _load_feature_rows("test", stability_columns)
    later_labels = scorer.predict(later)
    later_shares = pd.Series(later_labels).value_counts(normalize=True).sort_index()
    scoring_shares = pd.Series(all_labels).value_counts(normalize=True).sort_index()
    population_stability = pd.DataFrame(
        {"scoring_share": scoring_shares, "2018-04-30_share": later_shares}
    ).fillna(0)
    population_stability["absolute_share_difference"] = (
        population_stability["2018-04-30_share"] - population_stability["scoring_share"]
    ).abs()

    rfm = pd.DataFrame(
        {
            "customer_unique_id": source["customer_unique_id"],
            "segment_id": all_labels,
            "rfm_label": rfm_labels(source).reindex(source.index).to_numpy(),
        }
    )
    rfm_crosstab = pd.crosstab(rfm["segment_id"], rfm["rfm_label"])
    rfm_ari = float(adjusted_rand_score(rfm["segment_id"], rfm["rfm_label"]))
    rfm_cramers_v = cramers_v(rfm_crosstab.to_numpy())

    figures_dir = ROOT / "docs" / "figures"
    figure_paths = _write_figures(
        final_pipeline.named_steps["preprocessor"].transform(sample_features),
        sample_labels,
        profiles,
        figures_dir,
    )
    k_figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(k_table["k"], k_table["silhouette"], marker="o", label="Silhouette")
    axis.set_xlabel("k")
    axis.set_ylabel("Silhouette score")
    second_axis = axis.twinx()
    second_axis.plot(
        k_table["k"],
        k_table["stability_ari"],
        marker="s",
        color="darkorange",
        label="Stability ARI",
    )
    second_axis.axhline(config["min_stability_ari"], color="darkorange", linestyle="--")
    second_axis.set_ylabel("Mean stability ARI")
    axis.set_title("K selection signals on scoring-snapshot sample")
    k_figure.tight_layout()
    k_path = figures_dir / "segments_k_selection.png"
    k_figure.savefig(k_path, dpi=150)
    plt.close(k_figure)
    figure_paths.append(k_path)

    metrics = {
        "snapshot": snapshot,
        "scoring_customers": int(len(source)),
        "category_map": category_map,
        "selection_rule": selection_reason,
        "selected_k": chosen_k,
        "selected_model": model_type,
        "category_onehot_selected": include_category,
        "numeric_only_stability_ari": numeric_stability,
        "category_onehot_stability_ari": category_stability["mean_ari"],
        "k_selection": k_table.to_dict(orient="records"),
        "gmm_comparison": gmm,
        "profiles": profiles.to_dict(orient="records"),
        "validation_outcome_exploratory": validation_summary.to_dict(orient="records"),
        "population_stability_no_labels": population_stability.reset_index(
            names="segment_id"
        ).to_dict(orient="records"),
        "rfm_crosstab": rfm_crosstab.reset_index().to_dict(orient="records"),
        "rfm_adjusted_rand_index": rfm_ari,
        "rfm_cramers_v": rfm_cramers_v,
        "figures": [str(path.relative_to(ROOT)) for path in figure_paths],
    }
    metrics_path = ROOT / "metrics" / "segments.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2, default=float) + "\n", encoding="utf-8")
    k_table.drop(columns="stability_seed_and_bootstrap").to_csv(
        ROOT / "metrics" / "segments_k_selection.csv", index=False
    )
    profiles.to_csv(ROOT / "metrics" / "segments_profiles.csv", index=False)
    personas_path = ROOT / "docs" / "segment_personas.md"
    _write_personas(profiles, personas_path)

    tracking_run_id = None
    try:
        with start_run("segments", f"kmeans_k{chosen_k}") as run_context:
            log_params_flat(
                {
                    "segmentation": config,
                    "selected_k": chosen_k,
                    "model_type": model_type,
                    "category_onehot": include_category,
                }
            )
            chosen_metrics = k_table.loc[k_table["k"] == chosen_k].iloc[0]
            log_metrics_safe(
                {
                    "selected_silhouette": chosen_metrics["silhouette"],
                    "selected_stability_ari": selected_stability,
                    "selected_davies_bouldin": chosen_metrics["davies_bouldin"],
                    "gmm_best_bic": gmm["best_bic"],
                    "rfm_ari": rfm_ari,
                    "rfm_cramers_v": rfm_cramers_v,
                }
            )
            for artifact in [
                metrics_path,
                ROOT / "metrics" / "segments_k_selection.csv",
                personas_path,
                *figure_paths,
            ]:
                log_artifact_if_exists(artifact)
            tracking_run_id = run_context.info.run_id
    except Exception as error:
        metrics["mlflow_error"] = type(error).__name__
        metrics_path.write_text(
            json.dumps(metrics, indent=2, default=float) + "\n", encoding="utf-8"
        )
    metrics["mlflow_run_id"] = tracking_run_id
    metrics_path.write_text(json.dumps(metrics, indent=2, default=float) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "selected_k": chosen_k,
                "selected_model": model_type,
                "customers": len(source),
                "model": str(model_path),
                "scores": str(segments_path),
                "mlflow_run_id": tracking_run_id,
            },
            indent=2,
        )
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Phase 10 customer segmentation")
    parser.add_argument("command", choices=["run"])
    args = parser.parse_args()
    if args.command == "run":
        run()


if __name__ == "__main__":
    main()
