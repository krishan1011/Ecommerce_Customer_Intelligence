# Phase 12 findings: delivery delay risk

## Source reconciliation and label rules

The local source contains 112,279 item rows and 98,353 distinct orders. Order aggregation sums item price once into merchandise revenue and freight separately. At order grain, 96,211 orders are delivered; 8 lack an actual customer-delivery timestamp, while none lack the estimate. The primary timestamp label is available on 96,203 delivered orders: 7,822 late (8.13%). The calendar-day sensitivity gives 6,531 late (6.79%); 1,291 timestamp-late orders arrived later than midnight on the promised calendar date. The SQL/Phase 6 timestamp definition remains primary.

## Maturity and splits

| Cohort | Purchase window | Candidate orders | Eligible | Late | Prevalence | Exclusion counts |
|---|---|---:|---:|---:|---:|---|
| Train | through 2018-02-28 | 58,493 | 56,697 | 4,045 | 7.13% | 1,441 non-delivered; 2 missing actual; 353 delivered on/after validation origin |
| Validation | 2018-04-01–2018-05-31 | 13,787 | 13,519 | 895 | 6.62% | 240 non-delivered; 28 delivered on/after test origin |
| Test | 2018-07-01–2018-07-31 | 6,273 | 6,156 | 276 | 4.48% | 114 non-delivered; 3 missing actual |

Train labels mature strictly before 2018-04-01, validation labels strictly before 2018-07-01, and test labels no later than the local observation cutoff 2018-10-17 13:22:46. March and June are purge/maturation gaps. The test interval and label coverage were frozen before model development; its labels are not used for training, tuning, feature selection, calibration, thresholds, or policy selection.

## Leakage controls and model selection

The feature builder produces 98,353 unique order rows and a strict allowlist of purchase-time predictors. Seller and route event joins exclude actual outcomes at or after purchase time, including ties; future-event perturbation and current-outcome allowlist tests pass. A rolling-window future-event regression test found and fixed a boundary bug before the DVC feature stage was recorded. Validation and test historical features may include earlier delivered events from their own period only after those events were observable; the fitted estimator stays frozen.

The training command reads only train and validation feature parquet files. The test evaluator verifies synthetic JSON serialization, saves the model/data/split manifest, and then writes test predictions plus a hash and one-time guard before computing reports. Downstream scoring reuses the saved test prediction rows.

| Feature group | Definition | Feature count | Validation PR-AUC | ROC-AUC | Lift@10% | Brier |
|---|---|---:|---:|---:|---:|---:|
| A | Order characteristics | 12 | 0.0809 | 0.5693 | 1.30 | 0.2468 |
| B | Order + geography + calendar | 37 | 0.1634 | 0.7453 | 3.00 | 0.4028 |
| C | B + seller/route history; no promised estimate | 59 | 0.1120 | 0.6651 | 1.96 | 0.3601 |
| D | Full strict purchase-time model | 62 | 0.1752 | 0.7572 | 3.28 | 0.3622 |

These are uncalibrated logistic ablations; their Brier values are not directly comparable to the calibrated champion. Geography/calendar improved PR-AUC substantially over order-only; adding seller/route history without the promise estimate reduced this validation score; the full promised-date group raised it to the best development result. The promised-date availability assumption matters and needs an operational source check.

| Validation model ladder (raw candidate probabilities) | PR-AUC | ROC-AUC | Lift@10% | Brier |
|---|---:|---:|---:|---:|
| Dummy prior | 0.0662 | 0.5000 | 0.98 | 0.0618 |
| Logistic regression (C=0.1) | 0.1752 | 0.7572 | 3.28 | 0.3622 |
| Random forest (best AP grid row) | 0.1287 | 0.6795 | 2.47 | 0.2278 |
| HistGradientBoosting | 0.1599 | 0.7220 | 3.03 | 0.3483 |
| LightGBM (best AP grid row) | 0.1654 | 0.7197 | 2.94 | 0.2724 |

Logistic regression (`C=0.1`) was selected by validation PR-AUC (0.1752 versus the no-skill prevalence of 0.0662). A 1,000-replicate paired seven-day block bootstrap comparing the calibrated champion and logistic baseline returned AP difference CI [0.000, 0.000], so there is no clear paired difference. Validation AP 95% block-bootstrap CI is [0.1319, 0.2318].

Chronological out-of-fold calibration Brier was 0.09715 for sigmoid and 0.09644 for isotonic, a 0.73% relative gain. This is below the 1% rule, so sigmoid is frozen. On validation, raw Brier was 0.36220 and sigmoid Brier was 0.06175. The class-weighted raw probabilities were poorly calibrated; the notebook includes reliability curves.

## Final test, operational policy, and slices

The test was evaluated once after all feature/model/calibration/threshold/risk-band choices were frozen. The saved prediction hash, one-time evaluation count, model hash, metrics, slices, and action matrix are recorded in the evaluation manifest. The final evaluator computed one probability prediction per row; downstream score packaging reuses those saved test probabilities. See `metrics/delay_test.json` for the complete machine-readable table.

| Test metric | Value |
|---|---:|
| PR-AUC (95% seven-day block CI) | 0.0987 [0.0734, 0.1405] |
| ROC-AUC (95% seven-day block CI) | 0.6384 [0.5917, 0.6931] |
| Lift@10% | 2.43 |
| Brier | 0.0444 |
| Confusion matrix at frozen economic threshold | `[[5880, 0], [276, 0]]` |
| Saved test prediction hash | `8464b1a93236295287d1a57f181de411d504d2864a1f29cae3b8cc7879598d73` |
| Test inference count | 1 (6,156 rows) |

The frozen economic rule is no-intervention: validation expected value was non-positive for every order under the base assumptions. At top-risk capacity, the test policy captured 42/276 late orders at 5% capacity, 67/276 at 10%, and 103/276 at 20%, with precision 13.6%, 10.9%, and 8.4%, and recall 15.2%, 24.3%, and 37.3%.

| Test slice | n | Late | Late rate | Mean predicted risk | Note |
|---|---:|---:|---:|---:|---|
| Same state | 2,328 | 133 | 5.71% | 8.37% | At least 30 positives |
| Inter-state | 3,828 | 143 | 3.74% | 8.67% | At least 30 positives |
| Distance <=100 km | 1,271 | 93 | 7.32% | 8.40% | At least 30 positives |
| Distance 100-500 km | 2,219 | 60 | 2.70% | 8.49% | At least 30 positives |
| Distance 500-1,000 km | 1,535 | 39 | 2.54% | 8.63% | At least 30 positives |
| Distance >1,000 km | 1,108 | 81 | 7.31% | 8.77% | At least 30 positives |
| Single-seller | 6,059 | 276 | 4.56% | 8.57% | At least 30 positives |
| Multi-seller | 97 | 0 | 0.00% | 7.83% | Unreliable: fewer than 30 positives |
| New seller | 285 | 18 | 6.32% | 8.71% | Unreliable: fewer than 30 positives |
| Established seller | 5,871 | 258 | 4.39% | 8.55% | At least 30 positives |
| Promised <=7 days | 136 | 33 | 24.26% | 8.60% | At least 30 positives |
| Promised 8-14 days | 1,380 | 74 | 5.36% | 8.45% | At least 30 positives |
| Promised >14 days | 4,640 | 169 | 3.64% | 8.59% | At least 30 positives |

| Major customer state | n | Late | Late rate | Mean predicted risk |
|---|---:|---:|---:|---:|
| SP | 2,712 | 144 | 5.31% | 8.40% |
| RJ | 696 | 25 | 3.59% | 8.70% |
| MG | 644 | 11 | 1.71% | 8.47% |
| PR | 314 | 8 | 2.55% | 8.56% |
| RS | 308 | 6 | 1.95% | 8.70% |

| Major product category | n | Late | Late rate | Mean predicted risk |
|---|---:|---:|---:|---:|
| Health & beauty | 697 | 67 | 9.61% | 8.56% |
| Bed/bath/table | 508 | 13 | 2.56% | 8.55% |
| Watches/gifts | 500 | 14 | 2.80% | 8.50% |
| Housewares | 455 | 15 | 3.30% | 8.55% |
| Sports/leisure | 404 | 14 | 3.47% | 8.55% |

Across 111 reported slices, 96 have fewer than 30 late outcomes and are flagged unreliable. All slices show zero threshold-policy precision/recall because the frozen cost-based threshold is no-intervention.

The model overestimated overall test prevalence (mean risk about 8.5% versus 4.48% observed) after a lower-prevalence test period. The ≤7 day promise slice had 24.3% observed lateness versus 8.6% mean risk, showing underestimation there. These are descriptive findings, not grounds to retune on test.

Slice reports include sample size, positives, actual late rate, mean risk, PR-AUC, ROC-AUC, Brier, and frozen-policy precision/recall for geography, distance, seller count/history, customer state, category, promised window, and order value. Slices with fewer than 30 late outcomes are labeled unreliable.

The cost-policy assumptions are BRL 3 per intervention, BRL 30 avoidable loss per prevented late order, 25% assumed effectiveness, and 10% operating capacity. They are **ASSUMPTIONS**, not campaign results. The 27-case sensitivity table is `metrics/delay_economic_sensitivity.json`; the base case selects no intervention. More favorable cases are explicitly **SIMULATED**, not measured treatment effects. Capacity policies flag the top 5%, 10%, and 20% of risk. Simulated/expected values do not establish causality.

## Drivers and limitations

The executed notebook translates validation model associations into plain business language. Validation permutation importance showed the largest average-precision drops after shuffling seller completed-order count (0.088), seller prior-order count (0.084), promised-delivery length (0.065), seller historical late rate (0.044), and seller maximum late rate (0.033). In business terms, the ordering of risk is most sensitive to prior seller experience/outcomes, promised delivery length, and route history. Correlated seller-count features make individual coefficients unstable; these are predictive associations, not causes. Phase 6 described lower median review scores for late orders (2 versus 5); Phase 12 does not claim an intervention would improve reviews. Source age, delivered-order selection, ZIP-prefix distance, first-seller coordinate for multi-seller orders, and neutral cold-start risk limit deployment interpretation.

Saved score artifacts contain 98,236 order scores and 1,231 seller summaries. The evaluation action matrix contains 3,127 monitor orders (123 late), 1,940 proactive-review orders (131 late), and 1,089 normal-processing orders (22 late). No high-risk multi-seller rows met the coordination rule in this test set.
