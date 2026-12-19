# Delivery delay model card

## Intended use

Prioritize manual logistics monitoring for orders predicted to be late. This model estimates late-delivery risk **conditional on the order eventually being delivered**. At order placement, final delivery status is unknown, so this does not predict cancellation or non-delivery risk. It is a decision-support tool and must not automatically penalize customers or sellers.

## Training population and target

The order-grain retrospective population contains only delivered orders with an actual customer-delivery timestamp and a promised-delivery timestamp available under the configured maturation rules. The target follows SQL/Phase 6 exactly: `delivered_customer_ts > estimated_delivery_ts`. In this source the promised timestamp is midnight, which classifies later same-calendar-day delivery times as late. Calendar-day classification is reported separately as a development sensitivity.

| Cohort | Purchase dates | Eligible orders | Late | Prevalence |
|---|---|---:|---:|---:|
| Train | 2017-01-05–2018-02-28 | 56,697 | 4,045 | 7.13% |
| Validation | 2018-04-01–2018-05-31 | 13,519 | 895 | 6.62% |
| Test | 2018-07-01–2018-07-31 | 6,156 | 276 | 4.48% |

Actual delivery-time maturity checks apply row by row. Training labels were observed before validation began; validation labels were observed before the test origin; the test observation cutoff is 2018-10-17 13:22:46. The source contains 96,203 valid delivered labels overall, with 7,822 timestamp-late orders (8.13%). Eight delivered records lack actual timestamps and are unlabeled; non-delivered orders are excluded from supervised target metrics.

## Features and model

There is one row per order. Predictors include checkout order composition, separate item revenue and freight, approximate ZIP-prefix geography, static catalog metadata, purchase calendar, promised-delivery estimate, and seller/route/global outcome histories available strictly before purchase time. Tied completion timestamps are unavailable. Seller performance counts distinct seller/order pairs. Validation and test order histories update online only after earlier outcomes have actually completed; the classifier and preprocessing remain frozen.

Imputation, missingness indicators, rare-category grouping, one-hot encoding, and scaling are fitted inside the training pipeline. Payment fields are excluded because checkout-time availability is not established. IDs, final status, actual outcomes, reviews, and full-window product aggregates are prohibited predictors. The no-estimated-date ablation is reported in Phase 12 findings.

## Version 2 development champion

MLflow `delivery_delay_model@champion` points to version 2. The estimator is class-balanced histogram gradient boosting with 150 iterations, at most 15 leaves, learning rate 0.05 and 66 allowlisted predictors. It led the corrected validation search on average precision (0.1751, 95% seven-day block interval 0.1147 to 0.2395). ROC-AUC was 0.7250 and lift at 10% was 3.01. The paired AP interval versus logistic regression includes zero.

**No independent test estimate exists for version 2.** The original July evaluation is retracted because of misaligned historical priors. No new inference on July is permitted. The version 1 record remains in `metrics/delay_test.json` solely for audit. Use `metrics/delay_development.json` for corrected validation results.

## Calibration and decision policy

A sigmoid with a within-fold slope retained risk ordering. Forward Brier was 0.08039 for sigmoid and 0.08012 for isotonic. The 0.34% relative improvement fell below the 1% requirement. On validation Brier improved from 0.32223 to 0.09418 but remained worse than the training-prior dummy at 0.06185. Absolute risks are unreliable.

**SIMULATED** economics assume BRL 3 per review, BRL 30 loss per preventable late delivery, 25% effectiveness and a 10% capacity limit. At the selected 40.01% threshold, 292 orders qualified and 87 were late. The probability-based projection was BRL 26.55, but using observed captures under the same hypothetical effectiveness yields a loss of BRL 223.50. Avoid paid deployment. There is no causal evidence of effectiveness.

## Serving and recovery

Use the saved joblib wrapper with its predictor allowlist. The score parquet contains validation risk bands and suggested actions. The seller summary uses only the first listed seller and includes no labels. The executed notebook reads saved results. The frozen DVC evaluation outputs and tracked receipt protect July even if downstream work fails.

## Limitations

- Delivered-order conditioning creates selection bias: order-time serving cannot know which orders will eventually be delivered.
- The source is historical (2017–2018); performance may not transfer to current logistics conditions.
- ZIP-prefix geocodes are approximate, and multi-seller order distance uses the first-item seller location.
- Promised delivery date and static catalog metadata are assumed available at checkout; operational availability must be confirmed before deployment.
- The 0.50 global cold-start fallback is a neutral configured assumption before any completed outcome is observable.
- Seller, route, and state slices can have small positive counts; groups with fewer than 30 late outcomes are flagged as unreliable.
- Associations are predictive, not causal. Phase 6 found lower review scores among late orders descriptively, but this phase does not establish that preventing delay improves reviews.

## Prohibited use and monitoring

Do not use this score as a guarantee, causal intervention estimate, automated seller penalty, customer eligibility rule, or substitute for operational review. Monitor input drift, calibration, observed late rates, data freshness, and subgroup reliability before any live use. Retrain only under a new evaluation plan with a newly reserved temporal holdout.
