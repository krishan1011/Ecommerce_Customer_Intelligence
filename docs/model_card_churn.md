# Repeat-purchase model card

## Purpose

Estimate whether a known Olist customer makes a delivered repeat purchase within the configured horizon. The score supports prioritization and experiment design; it is not a causal estimate of offer impact.

## Data and target

- Entity: `customer_unique_id`.
- Feature windows: configured snapshots in `params.yaml`; H=90 days for the primary model.
- Train snapshots: 2017-05-31 and 2017-08-31; validation: 2017-12-31; test: 2018-04-30.
- Labels use delivered repeat orders in the half-open future window. Chronological purging is validated by `src.features`.
- H=90 observed repeat rates: train 0.912% (289 positive rows), validation 0.720% (303), test 0.624% (427).
- H=120 sensitivity uses the same snapshots; train 1.142%, validation 0.903%, test 0.782%.

## Features and preprocessing

Prior purchase recency/frequency/value, item price and freight summaries, categories, payment, reviews, delivery, geography, and calendar fields. Item revenue excludes freight. Numeric imputation and category encoding are fitted inside each train pipeline. Money fields use log1p; the linear pipeline scales numeric inputs. Boolean inputs pass through the numeric branch. Unknown categories are ignored and categories seen fewer than 20 times are grouped by the encoder.

## Validation results

The logistic model was selected by validation PR-AUC (0.01779; 95% customer bootstrap interval 0.01191–0.03243; no-skill prevalence 0.00720). Validation ROC-AUC was 0.586, lift@10% 2.11, and uncalibrated Brier 0.2325. See `metrics/churn_validation.json` for the full ladder and confidence intervals.

Calibration compared customer-grouped cross-fitted sigmoid and isotonic mappings. Isotonic was selected with Brier 0.007139 versus 0.007142 for sigmoid, a very small difference. The cross-fitted calibration plot is `docs/figures/churn_reliability.png`. Calibration estimates are uncertain with only 303 validation positives.

The validation threshold is 0.50 under ASSUMPTIONS: 20% margin, BRL 2 contact cost, 30% persuadable share, and training median order value BRL 84.99. Validation expected profit is BRL 1.10 total across the threshold-selected contacts. Top 10% contact policy expected profit is -BRL 8,071.15. These are assumption-based prioritization calculations, not realized campaign profit.

## One-time test evaluation

The reserved test evaluation was run once before the later validation-only isotonic model artifact rebuild. It recorded PR-AUC 0.01288 (95% bootstrap interval 0.00982–0.01654), ROC-AUC 0.569, lift@10% 1.99, Brier 0.00620, and confusion counts TN=67,970, FP=0, FN=427, TP=0 at the frozen no-contact threshold. The test prevalence was 0.624%. The subsequent validation-only rebuild selected isotonic and a 0.50 threshold; test was deliberately not reopened. Therefore test Brier/confusion values describe the earlier sigmoid-frozen policy and must not be presented as final isotonic-policy performance.

## Population slices

The one-time test report is in `metrics/churn.json`. It includes seen/unseen customers, monetary value terciles, single/multiple order customers, and top five states versus other states with n and positives. All listed slices had at least 30 positives; interpret small subgroup PR-AUC differences cautiously.

## Limitations and use

- Repeat purchase is rare (about 0.6–0.9% across H=90 splits), so precision is low and intervals are broad.
- About 97% of observed customers are single-order buyers; model ranking is weaker for this dominant group.
- Olist is historical marketplace data. The score does not prove that contacting a customer changes behavior.
- Economic inputs are explicitly ASSUMPTIONS and should be replaced with finance-approved estimates.
- The test threshold result was no contact. A live offer should be tested in a randomized holdout before rollout.
- SHAP was not run because the optional dependency is absent; permutation importance is a validation-only model reliance measure, not a causal effect.
