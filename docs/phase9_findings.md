# Phase 9 findings

## Audit and test protocol

Phases 0–8 were already committed. Neon was intentionally not used for Phase 9. The `extract` DVC stage is frozen because it requires a live database; missing local extraction parquet files were restored with `dvc pull`. Churn stages were run individually with `dvc repro --single-item`.

The prior test report came from an earlier sigmoid artifact and recorded a no-contact threshold. The saved model was subsequently rebuilt and its preprocessing/calibration implementation was corrected: booleans pass through and sigmoid is retained unless isotonic improves cross-validated Brier by more than 1% relative. Those fixes used no test metrics. Because the pipeline differed from the one in the earlier evaluation, the final pipeline was frozen and `final_test_evaluation()` was run exactly once more. No model, preprocessing, calibration, or threshold change followed that evaluation.

## Model ladder

The target is delivered repeat purchase within H=90 days. No-skill prevalence is 0.720% on validation and 0.624% on test. The validation champion is logistic regression. Confidence intervals use 1,000 customer-group bootstrap replicates. Bootstrap CIs are for PR-AUC; lift and ROC intervals are in the metrics JSON.

| Model | Validation PR-AUC (95% CI) | Validation ROC-AUC | Validation lift@10% | Validation Brier | Test PR-AUC (95% CI) | Test ROC-AUC | Test lift@10% | Test Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy prior | 0.00720 (0.00642–0.00801) | 0.500 | 1.12 | 0.00715 | 0.00624 (0.00569–0.00683) | 0.500 | 0.96 | 0.00621 |
| Logistic | 0.02071 (0.01230–0.03475) | 0.588 | 2.21 | 0.23731 | 0.01232 (0.00956–0.01761) | 0.586 | 2.06 | 0.19979 |
| Random forest | 0.01248 (0.01000–0.01737) | 0.582 | 2.11 | 0.04805 | 0.01035 (0.00828–0.01427) | 0.575 | 1.78 | 0.04196 |
| LightGBM | 0.01689 (0.01205–0.02838) | 0.572 | 2.15 | 0.16290 | 0.01533 (0.01062–0.02480) | 0.580 | 1.92 | 0.15108 |

Ladder Brier scores are from the uncalibrated estimator predictions; the selected model's final calibrated test Brier is shown in the two-run table below.

Paired customer-bootstrap PR-AUC intervals for LightGBM minus logistic are −0.01258 to 0.00318 on validation and −0.00107 to 0.01005 on test; both include zero. Boosting does not reliably beat logistic. LightGBM minus dummy is positive on validation (0.00516 to 0.02061) and test (0.00453 to 0.01835). The test verdict does not change model selection, which was frozen on validation.

## Historical and final test runs

| Run | Pipeline | PR-AUC (95% CI) | ROC-AUC | Lift@10% | Brier | Confusion matrix at threshold |
|---|---|---:|---:|---:|---:|---|
| Historical first run | Earlier sigmoid artifact | 0.01288 (0.00957–0.02057) | 0.569 | 1.99 | 0.006198 | TN 67,970; FP 0; FN 427; TP 0; threshold 1.0 |
| Final run | Corrected boolean passthrough and calibration rule; sigmoid | 0.01232 (0.00956–0.01761) | 0.586 | 2.06 | 0.006195 | TN 67,970; FP 0; FN 427; TP 0; threshold 1.0 |

The historical run is retained as originally measured. The final run is the sole additional test evaluation allowed by the test protocol. Both policies contact nobody at the threshold; neither confusion matrix measures the effect of a marketing campaign.

## Calibration and contact policy

The rule keeps sigmoid unless isotonic improves cross-validated Brier by more than 1% relative, because isotonic can create tied scores with about 300 validation positives. Here sigmoid Brier was 0.0071396 and isotonic was 0.0071493, so sigmoid was selected. Brier before calibration was 0.23731; after cross-fitted sigmoid calibration it was 0.0071396.

The validation profit-maximizing threshold is 1.0 (stored as the largest representable float below 1), with no contacts and expected profit BRL 0.00. Under the top-10% policy expected profit is −BRL 8,126.32. These calculations use the `ASSUMPTIONS` in `params.yaml`: margin 20%, contact cost BRL 2, persuadable share 30%, and training median order value BRL 84.99. Sensitivity covered contact costs BRL 0.50, 1, 2, 4, 8 crossed with persuadable shares 10%, 20%, 30%, 50%; all 20 combinations selected no contacts and expected profit BRL 0.00.

## Final test slices

Rows with fewer than 30 positives would be flagged unreliable. All reported slices exceed that minimum, though the 43-positive multiple-order group remains noisy.

| Slice | Customers | Positives | Test PR-AUC |
|---|---:|---:|---:|
| Seen in train | 21,264 | 107 | 0.01385 |
| Unseen in train | 47,133 | 320 | 0.01337 |
| Single order | 66,397 | 384 | 0.00727 |
| Multiple orders | 2,000 | 43 | 0.04367 |
| Value low | 22,799 | 140 | 0.00811 |
| Value middle | 22,799 | 131 | 0.01351 |
| Value high | 22,799 | 156 | 0.01718 |
| Top five states | 52,318 | 349 | 0.01249 |
| Other states | 16,079 | 78 | 0.01384 |

## Robustness and interpretation

These are validation-only comparisons; no additional test evaluation was run.

| Validation setting | Logistic PR-AUC | ROC-AUC | Lift@10% |
|---|---:|---:|---:|
| H=90, both train snapshots | 0.01777 | 0.586 | 2.11 |
| H=120, both train snapshots | 0.01924 | 0.585 | 2.08 |
| H=90, later train snapshot only | 0.02304 | 0.581 | 1.98 |

Top-decile H=90/H=120 membership Jaccard is 0.681. The ranking is broadly similar but individual top-decile membership is not stable enough to treat the two horizons as interchangeable.

Validation permutation importance uses 5,000 rows and two shuffles. `avg_days_between_orders` had the largest PR-AUC drop (0.00290), but it is missing for about 97% of customers. Its importance mostly reflects whether a customer has any prior repeat purchase, not the effect of having longer gaps between orders. Order frequency (0.00211), category mix (0.00131), and purchase month (0.00120) also helped ranking. Last-order lateness (0.00093), freight share (0.00082), and average review score (0.00044) added smaller signals. These are model reliance measurements, not causal effects. SHAP summary and three validation example plots are saved as `docs/figures/churn_shap_summary.png` and `churn_shap_customer_1.png` through `churn_shap_customer_3.png`; permutation importance is `docs/figures/churn_permutation_importance.png`.

## Economic interpretation

The validation-optimal threshold is 1.0, so the policy contacts nobody under the current assumptions. At a 1% purchase probability, expected gross value per contact is approximately `p × persuadable_share × margin_rate × AOV = 0.01 × 0.30 × 0.20 × BRL 84.99 = BRL 0.051`, below the BRL 2.00 contact cost. The break-even contact cost at that probability is about BRL 0.05; equivalently, at BRL 2 contact cost the break-even purchase probability is about 39.2%. Downstream consumers such as APIs and dashboards should use rank-based risk bands and the top-10% policy for prioritization rather than treating the no-contact threshold as a useful ranking cutoff.

## Scoring snapshot and action matrix

The unlabeled scoring snapshot is 2018-09-01 (analysis end plus one day). The Pandera-validated `customer_scores.parquet` contains 93,104 customers. Service recovery is flagged for 15,425 (16.6%) based on a review score at most 2 or late delivery. Value tiers are current monetary terciles pending Phase 10 CLV.

| Action segment | Customers |
|---|---:|
| high_high | 16,313 |
| high_mid | 15,280 |
| high_low | 16,317 |
| medium_high | 8,395 |
| medium_mid | 9,318 |
| medium_low | 9,229 |
| low_high | 6,327 |
| low_mid | 6,436 |
| low_low | 5,489 |

Check service recovery before promotional contact. All segment labels are the configured risk-band by value-tier matrix; offers remain conditional on positive expected profit.

## Experiment power and SIMULATED uplift

The observed H=90 training repeat rate is 0.9115%. Power uses two-sided alpha 5% and 80% power; SciPy results are cross-checked with statsmodels in an optional test.

| MDE | Treatment rate | Customers per arm |
|---|---:|---:|
| Relative +20% | 1.094% | 46,883 |
| Relative +30% | 1.185% | 21,774 |
| Relative +50% | 1.367% | 8,512 |
| Relative +100% | 1.823% | 2,547 |
| Absolute +0.25 pp | 1.162% | 25,763 |
| Absolute +0.50 pp | 1.412% | 7,208 |
| Absolute +1.00 pp | 1.912% | 2,184 |

The simulation uses 20 seeds per scenario, a two-model LightGBM T-learner, random treatment, outcomes sampled from the calibrated baseline, and a 10% contact budget. Scenario A assigns a 30% relative lift only for late last delivery and recency under 90 days. Scenario B assigns a 100% relative lift to that eligible group. These outcomes are `SIMULATED`, not observed treatment effects. At roughly 1% base rates, the learner is noisy.

| SIMULATED scenario | Policy | Uplift@10 mean ± SD | Incremental profit BRL mean ± SD |
|---|---|---:|---:|
| A | Random | 0.000 ± 0.000 | −1,261.54 ± 0.13 |
| A | Highest propensity | 0.099 ± 0.256 | −1,261.73 ± 0.15 |
| A | Predicted uplift | 0.000 ± 0.000 | −1,261.37 ± 0.53 |
| A | Oracle | 0.019 ± 0.048 | −1,257.79 ± 0.40 |
| B | Random | 0.000 ± 0.000 | −1,260.43 ± 0.41 |
| B | Highest propensity | 0.000 ± 0.041 | −1,261.12 ± 0.52 |
| B | Predicted uplift | 0.000 ± 0.000 | −1,259.77 ± 2.00 |
| B | Oracle | 0.021 ± 0.052 | −1,247.85 ± 1.45 |

SIMULATED Qini mean ± SD is 0.00031 ± 0.00563 for scenario A and 0.00138 ± 0.00438 for scenario B. Policies do not establish who responds to a real offer. A real campaign would need the randomized test designed in `docs/experiment_design.md`.

## Reproducibility and artifacts

`ChurnModel` is pickle-stable at `src.churn.ChurnModel`; the pipeline, calibrator, validation-frozen threshold, feature list, and metadata are in `models/churn_pipeline.joblib`. MLflow registered `churn_model` alias `champion`, version 4. `dvc.yaml` has isolated `train_churn`, `score_churn`, and `decision_layer` stages with metrics files; the database-backed `extract` stage is frozen. The executed notebook `notebooks/03_churn.ipynb` is under 8 MB and reads Phase 9 artifacts without loading the test split.
