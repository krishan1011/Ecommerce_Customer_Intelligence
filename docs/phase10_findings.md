# Phase 10 findings

All Phase 10 work used local parquet data; Neon was not accessed. The scoring snapshot is 2018-09-01. Histories use delivered orders strictly before each snapshot. Revenue is item price; freight is separate. The test cohort is report-only and did not influence segmentation or penalty selection.

## Segmentation

The scaler was fit on a seeded sample of 20,000 customers. Category one-hot features were retained because ARI 0.937 improved over numeric-only ARI 0.803. Selection rule, set before fitting: stability ARI >= 0.80, then highest silhouette; if none meets the threshold, choose the largest k within 0.02 of best stability. Keep KMeans unless GMM improves both configured BIC and stability criteria.

| k | Inertia | Silhouette (10k sample) | Davies-Bouldin | Mean stability ARI |
|---:|---:|---:|---:|---:|
| 3 | 135,501.0 | 0.181 | 1.361 | 0.875 |
| 4 | 115,082.7 | 0.219 | 1.197 | 0.936 |
| 5 | 95,024.4 | 0.223 | 0.970 | 0.747 |
| 6 | 78,537.0 | 0.245 | 0.893 | 0.640 |
| 7 | 67,293.2 | 0.254 | 0.924 | 0.803 |
| 8 | 59,346.1 | 0.249 | 0.921 | 0.906 |

Chosen k=7: stability threshold met; maximum silhouette. GMM's best BIC was at 8 components, but stability ARI 0.595 did not meet the gain rule.

### Personas and validation check (descriptive only)

| ID | Persona | Size | Revenue share | Validation n | Positives | Repeat rate | Recommended action |
|---:|---|---:|---:|---:|---:|---:|---|
| 0 | Value-conscious customers | 24,394 | 6.54% | 10,340 | 71 | 0.69% | Prefer low-cost service and cross-category discovery. |
| 1 | Dormant low-engagement buyers | 14,406 | 32.76% | 6,658 | 58 | 0.87% | Use low-cost win-back tests only when expected profit is positive. |
| 2 | Home And Furniture value-conscious customers | 43,696 | 46.45% | 19,212 | 104 | 0.54% | Prefer low-cost service and cross-category discovery. |
| 3 | Delivery recovery candidates | 599 | 0.80% | 365 | 4 | 1.10% | Resolve delivery issues and review feedback before any promotional contact. |
| 4 | Home And Furniture delivery recovery candidates | 7,164 | 7.88% | 1,977 | 13 | 0.66% | Resolve delivery issues and review feedback before any promotional contact. |
| 5 | High-value repeaters | 2,780 | 5.48% | 1,148 | 37 | 3.22% | Offer loyalty and replenishment benefits when expected profit is positive. |
| 6 | Growing repeat customers | 65 | 0.10% | 2,366 | 16 | 0.68% | Support repeat behavior with relevant category reminders. |

Validation outcomes were not used to select k, and test labels were not read for segmentation. The unlabeled 2018-04-30 cohort shows recent-customer segment 6 rising from 0.07% to 4.18%; monitor mix shift. See [segment_personas.md](segment_personas.md) and `docs/figures/`.

### RFM comparison
ARI 0.036; Cramer's V 0.447. Low ARI means individual assignments differ, while V shows moderate association. Clusters split one-order customers by value, category, delivery and review traits.

| Cluster | At risk | Champions | Lost | Loyal | Potential loyalists | Recent one-time buyers |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 9829 | 0 | 0 | 14565 |
| 1 | 0 | 0 | 5347 | 0 | 0 | 9059 |
| 2 | 0 | 0 | 17813 | 0 | 0 | 25883 |
| 3 | 1 | 0 | 182 | 6 | 2 | 408 |
| 4 | 0 | 0 | 2812 | 0 | 0 | 4352 |
| 5 | 1195 | 59 | 0 | 928 | 598 | 0 |
| 6 | 0 | 0 | 62 | 0 | 0 | 3 |

PCA is a communication projection only; it does not define segments.

## BG/NBD validation

`lifetimes==0.11.3` was installed and attempted, but its optimizer did not converge on these sparse histories. A SciPy maximum-likelihood fallback is used, with times in months and dropout shape constrained above 1 to ensure finite expected counts. The validation-selected penalty is **1.0** and was frozen before the single test report; each fit uses only pre-T history.

The baseline assigns every customer the validation mean of 0.00770 repeat purchases per customer.

| Split | Customers | Predicted orders | Actual orders | Aggregate error | MAE | Baseline total | Baseline MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 42,066 | 125.7 | 324 | -61.21% | 0.01038 | 324.0 | 0.01529 |
| Test | 68,397 | 175.9 | 446 | -60.55% | 0.00895 | 526.8 | 0.01413 |

### Validation prior-repeat slices

| Prior repeats | n | Predicted | Actual | Mean predicted | Mean actual |
|---|---:|---:|---:|---:|---:|
| 0 | 40,897 | 101.0 | 278 | 0.0025 | 0.0068 |
| 1 | 1,076 | 3.6 | 29 | 0.0034 | 0.0270 |
| 2+ | 93 | 21.0 | 17 | 0.2260 | 0.1828 |

### Validation predicted deciles (10 is highest)

| Decile | n | Predicted purchases | Actual purchases |
|---:|---:|---:|---:|
| 1 | 4,206 | 2.9 | 32 |
| 2 | 4,207 | 3.9 | 25 |
| 3 | 4,206 | 4.6 | 25 |
| 4 | 4,207 | 5.4 | 32 |
| 5 | 4,207 | 6.5 | 35 |
| 6 | 4,206 | 8.0 | 33 |
| 7 | 4,207 | 10.4 | 23 |
| 8 | 4,206 | 14.3 | 25 |
| 9 | 4,207 | 17.8 | 36 |
| 10 | 4,207 | 51.8 | 58 |

### Validation ranking vs frozen Phase 9 repeat probability

| Score | PR-AUC | Lift@10% |
|---|---:|---:|
| Expected purchases, 90d | 0.0239 | 1.617 |
| Phase 9 repeat probability | 0.0207 | 2.211 |

Paired customer bootstrap (500 repeats), expected-purchases minus churn: PR-AUC 95% CI [-0.0086, 0.0187], lift@10% CI [-1.000, -0.100]. Test intervals include zero. The model improves MAE over the constant baseline but underpredicts aggregate volume by about 61%; use expected purchases mainly as a relative rank.

### Test prior-repeat slices

| Prior repeats | n | Predicted | Actual | Mean predicted | Mean actual |
|---|---:|---:|---:|---:|---:|
| 0 | 66,397 | 142.4 | 395 | 0.0021 | 0.0059 |
| 1 | 1,837 | 5.5 | 32 | 0.0030 | 0.0174 |
| 2+ | 163 | 28.0 | 19 | 0.1717 | 0.1166 |

### Test predicted deciles (10 is highest)

| Decile | n | Predicted purchases | Actual purchases |
|---:|---:|---:|---:|
| 1 | 6,839 | 3.7 | 28 |
| 2 | 6,840 | 5.1 | 30 |
| 3 | 6,840 | 6.1 | 36 |
| 4 | 6,839 | 7.4 | 48 |
| 5 | 6,840 | 9.1 | 38 |
| 6 | 6,840 | 10.5 | 25 |
| 7 | 6,839 | 13.4 | 43 |
| 8 | 6,840 | 17.3 | 44 |
| 9 | 6,840 | 24.5 | 53 |
| 10 | 6,840 | 78.8 | 101 |

### Test ranking vs frozen Phase 9 repeat probability

| Score | PR-AUC | Lift@10% |
|---|---:|---:|
| Expected purchases, 90d | 0.0182 | 2.225 |
| Phase 9 repeat probability | 0.0123 | 2.061 |

Paired customer bootstrap (500 repeats), expected-purchases minus churn: PR-AUC 95% CI [-0.0000, 0.0145], lift@10% CI [-0.311, 0.583]. Test intervals include zero. The model improves MAE over the constant baseline but underpredicts aggregate volume by about 61%; use expected purchases mainly as a relative rank.

## Gamma-Gamma and 12-month CLV

Frequency/monetary-value correlation among repeat customers is 0.0044; Gamma-Gamma independence is plausible. Penalizer 0.01; fitted parameters `{'p': 4.003938572287278, 'q': 0.5434267174421867, 'v': 3.7024201274408504}`.

One-time buyers use empirical-Bayes shrinkage toward the global repeat-customer average: w=tau?/(tau?+sigma?/n). tau?=18,364.22; sigma?=863.20; global order value BRL 123.02. Weight increases with observed repeat-order count.

CLV = sum of monthly expected purchases ? expected item revenue per order ? 20% margin, discounted at 1% monthly for 12 months. Treat currency as assumption-sensitive and use relative ranking first. Top decile share of total estimated CLV is 42.05%; total is BRL 10,765.06.

## Unified action matrix

See [action_matrix.md](action_matrix.md) for counts and expected profits. Under the BRL 2 contact cost, 30% persuadable share, 20% margin and training-window item AOV, all cells have negative expected profit; require positive expected profit and contact eligibility before offers.

## Reproducibility

Segmentation MLflow run `03c98fa3801c44999bea0ea748fcc5ba`; CLV run `31aec5efdcbd4c61aca41590396a2d93`. DVC stages: `segmentation`, `clv`, `customer_scores`; extraction remains frozen. Limitations: ~97% one-time buyers, small repeat sample, one history window, possible population shift and lifetimes nonconvergence; no causal claims.
