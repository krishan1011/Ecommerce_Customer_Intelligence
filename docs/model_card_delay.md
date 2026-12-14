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

**Selected model:** balanced L2 LogisticRegression (`C=0.1`), 62 strict predictors, selected by validation PR-AUC. MLflow registered it as `delivery_delay_model`, version 1, alias `champion`. Validation PR-AUC was 0.1752 (95% seven-day block CI 0.1319–0.2318), ROC-AUC 0.7572, Lift@10% 3.28, and calibrated Brier 0.06175. The final test PR-AUC was 0.0987 (95% CI 0.0734–0.1405), ROC-AUC 0.6384 (95% CI 0.5917–0.6931), Lift@10% 2.43, and Brier 0.04438. No test metric was used for selection.

## Calibration and decision policy

Sigmoid calibration is frozen: chronological out-of-fold Brier was 0.09715 for sigmoid and 0.09644 for isotonic, a 0.73% relative gain, below the 1% rule. Validation Brier decreased from 0.36220 raw to 0.06175 after sigmoid calibration. Capacity policies flag the top 5%, 10%, and 20% of validation risk. The expected-value policy uses explicit **ASSUMPTIONS** from `params.yaml`: intervention cost BRL 3, avoidable loss BRL 30, intervention effectiveness 25%, and maximum operating capacity 10%. The base case selected no intervention because no validation order had positive expected value. These are not observed intervention effects. Any expected savings are assumption-based and do not demonstrate that action prevents delay.

## Performance and uncertainty

See `docs/phase12_findings.md` for validation and single final test performance, temporal-block confidence intervals, the paired bootstrap verdict, confusion matrix, operating policies, and slice results. Test predictions are checkpointed once at `data/processed/delay/test_predictions.parquet`; later reports consume that saved file. The checkpoint manifest includes the frozen model hash, prediction hash, and count of one test evaluation.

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
