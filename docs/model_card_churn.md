# Churn / repeat-purchase model card

## Intended use

This model ranks Olist customers by their probability of making another delivered purchase within the configured 90-day horizon. It supports analysis and cautious campaign prioritization. It does not estimate the causal effect of an offer and is not evidence of campaign profitability.

## Data and target

Customer identity is `customer_unique_id`. The target is a repeat purchase within 90 days of the snapshot. Features use pre-snapshot events and the train, validation, and test snapshots use the purged chronological layout in `params.yaml`. Training contains 31,705 customer snapshots and 289 positives (0.912%); validation has 42,066 and 303 positives (0.720%); test has 68,397 and 427 positives (0.624%).

Preprocessing uses training-fitted median imputation with missingness indicators, `log1p` for money fields, scaling for linear models, grouped one-hot encoding for categorical fields, and passthrough booleans. Model selection and calibration use validation only. The selected model is regularized logistic regression.

## Validation and final test results

The model was selected by validation PR-AUC (0.02071; 95% customer-bootstrap CI 0.01230–0.03475), versus a no-skill rate of 0.00720. Validation ROC-AUC was 0.588 and lift@10% was 2.21. The complete ladder and final test intervals are in `metrics/churn_validation.json` and summarized in `docs/phase9_findings.md`.

Ladder Brier scores are for uncalibrated estimator outputs. The test-run Brier below is for the final calibrated logistic model.

| Test run | Model/calibration policy | PR-AUC (95% CI) | ROC-AUC | Lift@10% | Brier | Confusion at frozen threshold |
|---|---|---:|---:|---:|---:|---|
| Historical, first run | Earlier sigmoid pipeline, no-contact threshold | 0.01288 (0.00957–0.02057) | 0.569 | 1.99 | 0.006198 | TN 67,970; FP 0; FN 427; TP 0 |
| Final, one permitted rerun | Corrected boolean passthrough and calibration decision rule; sigmoid; no-contact threshold | 0.01232 (0.00956–0.01761) | 0.586 | 2.06 | 0.006195 | TN 67,970; FP 0; FN 427; TP 0 |

The second test evaluation was necessary because the first report preceded the final implementation: boolean features were corrected to pass through preprocessing, and calibration selection was changed to retain sigmoid unless isotonic improves cross-validated Brier by more than 1% relative. These implementation decisions were made without consulting test metrics. The model, preprocessing, calibration, and threshold are now frozen. The test threshold selects no contacts, so its confusion matrix is the no-contact baseline and does not demonstrate campaign performance.

The paired customer-bootstrap interval for LightGBM minus logistic PR-AUC includes zero on validation (−0.01258 to 0.00318) and test (−0.00107 to 0.01005). The data do not support a claim that boosting beats logistic. LightGBM exceeds the dummy baseline on validation and test, with paired intervals above zero.

## Calibration and decision policy

Customer-grouped cross-fitting gave sigmoid Brier 0.0071396 and isotonic Brier 0.0071493. The selected sigmoid Brier improved from 0.23731 before calibration to 0.0071396. The rule is to keep sigmoid unless isotonic reduces cross-validated Brier by more than 1% relative; isotonic was worse here.

The validation threshold is 1.0 (stored as the largest representable value below 1), producing no contacts and estimated total profit BRL 0.00. The top-10% policy is estimated at −BRL 8,126.32. These are `ASSUMPTIONS` from `params.yaml`: 20% margin, BRL 2 contact cost, 30% persuadable share, and the training median order value BRL 84.99. Sensitivity was checked over contact costs BRL 0.50, 1, 2, 4, and 8 and persuadable shares 10%, 20%, 30%, and 50%; the optimum was no contact in all 20 combinations. This is an assumption-based decision calculation, not realized profit.

## Interpretation

Validation-only permutation importance and SHAP figures are in `docs/figures/churn_permutation_importance.png`, `churn_shap_summary.png`, and `churn_shap_customer_1.png` through `churn_shap_customer_3.png`. Permutation importance measures ranking reliance, not causal impact. `avg_days_between_orders` had the largest PR-AUC drop when shuffled (0.00290), but it is missing for about 97% of customers. Its importance mostly reflects whether a customer has any prior repeat purchase, not the effect of having longer gaps between orders. Order frequency (0.00211), product category mix (0.00131), and last-purchase month (0.00120) contributed ranking signal. Delivery lateness and freight share also contributed (0.00093 and 0.00082). The individual SHAP plots explain three validation examples only.

## Economic interpretation

The validation-optimal threshold is 1.0, which means no contact under the current assumptions. At a 1% purchase probability, expected gross value per contact is about `p × persuadable_share × margin_rate × AOV = 0.01 × 0.30 × 0.20 × BRL 84.99 = BRL 0.051`, compared with the BRL 2.00 contact cost. The break-even contact cost at a 1% purchase probability is about BRL 0.05; with a BRL 2.00 contact cost, the break-even purchase probability is about 39.2%. Downstream consumers such as APIs and dashboards should use rank-based risk bands and the top-10% policy for prioritization rather than using the no-contact threshold as a ranking cutoff.

## Limitations and monitoring

- The repeat rate is below 1%; bootstrap intervals are wide and subgroup estimates are noisy.
- The threshold policy contacts nobody under the current economic assumptions.
- Uplift results are `SIMULATED`; only a randomized campaign can establish incremental response or profit.
- The H=120 top-decile overlap with H=90 is imperfect (Jaccard 0.681).
- Review and delivery features are historical associations, not intervention effects.
- A real campaign would need the randomized test designed in `docs/experiment_design.md`.

The registered MLflow model name is `churn_model`, alias `champion`, version 4. Local scoring writes the 2018-09-01 snapshot to `data/processed/scores/customer_scores.parquet` and validates it with the customer-score Pandera schema.
