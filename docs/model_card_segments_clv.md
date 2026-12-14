# Model card: customer segments and CLV

## Intended use

Describe the 2018-09-01 customer base with stable operational personas, then rank customers by estimated 12-month gross-margin value. Use segment names for communication and CLV primarily as a relative ranking. These outputs are not causal effects, individual guarantees, or a calibrated financial forecast.

## Data and leakage controls

- Customer grain: `customer_unique_id`.
- Segmentation uses the latest local customer feature snapshot. The scaler is fitted on a seeded 20,000-customer sample; the selected clustering model is then fit on that sample and applied to the full snapshot.
- CLV summary features use delivered orders strictly before each snapshot T. `frequency` is delivered orders minus one, recency and age are measured in days, and monetary value is mean repeat-order item revenue. Freight is excluded.
- Validation (2017-12-31) selects the BG/NBD penalizer. Test (2018-04-30) is reported once with that penalty frozen. Test outcomes do not select segmentation, penalties, or model settings.
- Gamma-Gamma is fit on repeat customers only. One-time customers use a repeat-customer empirical-Bayes average-order-value fallback.

## Methods

Segmentation compares KMeans candidates k=3..8 on inertia, 10,000-row silhouette, Davies-Bouldin index, and five seeded plus five bootstrap stability fits (mean adjusted Rand index). The configured rule requires stability ARI >=0.80, then chooses the highest silhouette. Category one-hot encoding is kept only when it improves stability by the configured minimum. A Gaussian mixture is accepted only when both its BIC improvement and stability gain clear configured thresholds. PCA is a communication plot only.

`lifetimes==0.11.3` was installed and tried for BG/NBD, but did not converge on the sparse Olist repeat history. The implementation uses the equivalent BG/NBD likelihood optimized with SciPy. Time is converted from days to months for fitting; the dropout shape is constrained above one to keep expected counts finite. The selected penalizer is 1.0. The model underpredicts aggregate repeat-order volume by about 61% on validation and test, while customer MAE is better than the validation-rate baseline. Treat `expected_purchases_90d` as a ranking signal rather than a calibrated count.

The repeat-customer correlation between frequency and monetary value is 0.0044, supporting the Gamma-Gamma independence assumption in this sample. Gamma-Gamma penalizer is 0.01. Fitted parameters and evaluation details are in `metrics/clv.json`.

For one-time buyers, the empirical-Bayes estimate is:

`shrunk_value = global_repeat_mean + w * (customer_mean - global_repeat_mean)`

`w = tau² / (tau² + sigma² / n)`

where `tau²` is between-customer variance in repeat-customer mean order value, `sigma²` is within-customer order-value variance, and `n` is observed repeat-order count. With no repeat orders, the global repeat-customer mean is used. The estimate is item revenue only.

12-month CLV is the sum of monthly expected purchases × expected item value × the configured 20% margin, discounted at 1% monthly. The top scoring decile accounts for about 42.1% of estimated total CLV. All assumptions are in `params.yaml`.

## Validation and limitations

Segmentation yields k=7 with mean stability ARI 0.803. RFM and clustering have ARI 0.036 and Cramer's V 0.447, so the partitions are associated but assign customers differently. Validation segment outcomes are descriptive only. The 2018-04-30 unlabeled share for the recent-customer segment is 4.18%, compared with 0.07% on the scoring snapshot; monitor population mix.

About 97% of customers have one order. The repeat-customer sample is small, only one historical window is evaluated, expected repeat volume is underpredicted, and the lifetimes optimizer does not converge on the full sparse cohort. Ranking intervals versus the frozen Phase 9 probability include zero on test. No causal interpretation is supported. Offers should use eligibility and expected-profit gates; under current assumptions all action-matrix cells have negative expected profit.

## Artifacts

- `models/segmentation.joblib` (local DVC output)
- `data/processed/scores/customer_segments.parquet`
- `data/processed/scores/clv_predictions.parquet`
- `data/processed/scores/customer_scores.parquet`
- `metrics/segments.json`, `metrics/clv.json`, `metrics/customer_scores.json`
- `docs/phase10_findings.md`, `docs/segment_personas.md`, `docs/action_matrix.md`
