import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from src.segmentation import (
    CATEGORY_GROUPS,
    build_category_map,
    choose_k,
    make_pipeline,
    map_category_group,
    prepare_features,
    rfm_labels,
    stability_ari,
)


def _segmentation_frame(size=30):
    return pd.DataFrame(
        {
            "customer_unique_id": [f"c{index:04d}" for index in range(size)],
            "recency_days": np.arange(size, dtype=float),
            "frequency": np.ones(size, dtype=int),
            "monetary_total": np.arange(size, dtype=float) + 1,
            "avg_review_score": [np.nan if index % 5 == 0 else 4.0 for index in range(size)],
            "has_review": [index % 5 != 0 for index in range(size)],
            "late_delivery_share": np.zeros(size),
            "freight_share": np.full(size, 0.1),
            "avg_installments": np.ones(size),
            "top_category": ["bed_bath_table", "health_beauty"] * (size // 2)
            + (["bed_bath_table"] if size % 2 else []),
        }
    )


def test_synthetic_blobs_recover_the_right_partition():
    values, truth = make_blobs(n_samples=600, centers=4, cluster_std=0.25, random_state=17)
    predicted = KMeans(n_clusters=4, n_init=20, random_state=11).fit_predict(values)
    assert adjusted_rand_score(truth, predicted) > 0.98


def test_stability_is_high_for_separated_blobs_and_lower_for_noise():
    blobs, _ = make_blobs(n_samples=500, centers=4, cluster_std=0.2, random_state=7)
    noise = np.random.default_rng(7).normal(size=(500, 6))
    blob_stability = stability_ari(
        blobs,
        4,
        seed=7,
        seed_repeats=5,
        bootstrap_repeats=5,
        n_init=3,
    )["mean_ari"]
    noise_stability = stability_ari(
        noise,
        4,
        seed=7,
        seed_repeats=5,
        bootstrap_repeats=5,
        n_init=3,
    )["mean_ari"]
    assert blob_stability > 0.9
    assert noise_stability < blob_stability


def test_scaler_is_fitted_only_on_the_segmentation_sample():
    frame = _segmentation_frame(30)
    features = prepare_features(frame)
    pipeline = make_pipeline(3, include_category=False, seed=42, n_init=2)
    pipeline.fit(features.iloc[:10])
    observed = pipeline.named_steps["preprocessor"].named_transformers_["money"]
    expected_mean = np.log1p(features.iloc[:10]["monetary_total"]).mean()
    full_mean = np.log1p(features["monetary_total"]).mean()
    assert observed.named_steps["scale"].mean_[0] == pytest.approx(expected_mean)
    assert observed.named_steps["scale"].mean_[0] != pytest.approx(full_mean)


def test_category_group_map_covers_present_categories_and_unknown_defaults_to_other():
    frame = _segmentation_frame()
    mapping = build_category_map(frame["top_category"])
    assert set(mapping) == set(frame["top_category"].unique())
    assert set(mapping.values()) <= set(CATEGORY_GROUPS)
    assert map_category_group("brand_new_category") == "other"


def test_category_group_map_covers_all_categories_in_local_feature_data():
    path = "data/processed/features/latest_customer_features.parquet"
    try:
        categories = pd.read_parquet(path, columns=["top_category"])["top_category"]
    except FileNotFoundError:
        pytest.skip("scoring snapshot parquet is absent")
    mapping = build_category_map(categories)
    assert set(mapping.values()) <= set(CATEGORY_GROUPS)
    assert categories.map(map_category_group).notna().all()


def test_rfm_ntile_scores_are_tie_safe_and_produce_business_labels():
    frame = pd.DataFrame(
        {
            "customer_unique_id": [f"c{index}" for index in range(20)],
            "recency_days": [10.0] * 20,
            "frequency": [1] * 18 + [2, 3],
            "monetary_total": [100.0] * 20,
        }
    )
    labels = rfm_labels(frame)
    assert len(labels) == len(frame)
    assert set(labels) <= {
        "Champions",
        "Loyal",
        "At risk",
        "Lost",
        "Potential loyalists",
        "Recent one-time buyers",
    }


def test_choose_k_uses_stability_then_silhouette_and_fallback_rule():
    metrics = pd.DataFrame(
        {
            "k": [3, 4, 5],
            "stability_ari": [0.91, 0.84, 0.80],
            "silhouette": [0.62, 0.73, 0.70],
        }
    )
    assert choose_k(metrics, min_stability=0.80)[0] == 4
    unstable = metrics.assign(stability_ari=[0.78, 0.79, 0.78])
    assert choose_k(unstable, min_stability=0.80, fallback_tolerance=0.02)[0] == 5
