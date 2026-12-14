# Phase 12 delay-risk design

## Prediction and target

At order placement timestamp `T = purchase_ts`, estimate the probability an order will be late, conditional on the order eventually being delivered. The primary label follows the SQL and Phase 6 convention exactly:

```text
label_late = delivered_customer_ts > estimated_delivery_ts
```

Both operands are timestamps. In this extract `estimated_delivery_ts` is always midnight (`00:00:00`), so same-calendar-day deliveries later than midnight count as late under the established SQL rule. A calendar-day-only definition is a development sensitivity analysis; it does not replace the primary target.

This is a retrospective supervised population of eventually delivered orders. At order placement the model cannot know whether an order will ultimately be delivered. Canceled, unavailable, undelivered, missing-actual, and immature outcomes are excluded from supervised labels and counted explicitly. Current/final status and outcome fields are for label construction and availability checks only.

## Source audit and exclusions

`orders_enriched.parquet` has 112,279 item rows and 98,353 unique orders across the statuses in the configured purchase window. The source ends at purchase time 2018-08-29 and the latest recorded customer delivery is 2018-10-17 13:22:46. At order grain there are 96,211 delivered orders; eight lack an actual delivery timestamp; none lack the estimate. The established timestamp target is available for 96,203 delivered orders: 7,822 late (8.13%). Calendar-day sensitivity identifies 6,531 late (6.79%); 1,291 orders were delivered after midnight but on the estimate calendar date. The primary target remains the timestamp comparison.

## Frozen chronological split and label maturity

Use the proposed order-time boundaries, subject to explicit actual-outcome availability:

| Cohort | Purchase interval | Label must be available by | Eligible labels | Late | Prevalence |
|---|---|---|---:|---:|---:|
| Train | through 2018-02-28 | before 2018-04-01 | 56,697 | 4,045 | 7.13% |
| Validation | 2018-04-01 through 2018-05-31 | before 2018-07-01 | 13,519 | 895 | 6.62% |
| Final test | 2018-07-01 through 2018-07-31 | by observation cutoff 2018-10-17 13:22:46 | 6,156 | 276 | 4.48% |

The split candidates contain 58,493 train-period, 13,787 validation-period, and 6,273 test-period orders. Train excludes 1,441 non-delivered, 2 missing actual-delivery, and 353 not delivered strictly before the validation origin. Validation excludes 240 non-delivered and 28 not delivered strictly before the test origin. Test excludes 114 non-delivered and 3 missing actual-delivery outcomes; all included test deliveries had completed by the source cutoff. No order belongs to more than one cohort. March and June are purge/maturation gaps. A nominal 30-day gap is not treated as proof of maturity; each included row is checked against its actual delivery timestamp.

The test boundary is frozen before model development. Only its date coverage and label availability were inspected to establish that the source supports the proposed out-of-time interval. Test labels, prevalence, and outcomes are not inputs to training, feature selection, model/calibration/threshold selection, or sensitivity analysis.

Training labels must have `delivered_customer_ts < validation_start`; validation labels must have `delivered_customer_ts < test_start`. Test labels are evaluable only when the actual delivery timestamp is no later than the configured observation cutoff. Reported test prevalence is descriptive only.

Expanding development folds, fit end, evaluation dates, and maturity checks are configured in `params.yaml`. Each fold's training labels must be observable before its evaluation start. The final model fits on the complete eligible training cohort; validation selects the model and calibrator, then selects capacity and economic policies. Test is opened only after a serialized frozen-model manifest and synthetic report-serialization preflight succeed.

## Feature availability and selection bias

Only values available at purchase timestamp enter predictors. Actual delivery and final status are restricted to the label and to historical events whose actual completion timestamp is strictly earlier than each row's purchase timestamp. Tied completion/purchase timestamps are excluded. Historical seller and route outcomes update in timestamp order; validation/test rows may use earlier outcomes already observed by their own prediction times, simulating online feature updates, while the fitted classifier and preprocessing stay frozen.

Seller performance uses distinct seller/order pairs, and route performance uses distinct order/route pairs. Sparse rates shrink toward the global historical rate strictly before `T`; before any global outcome exists, a configurable neutral 0.50 assumption is used. Audit timestamp columns record the latest outcome used and are prohibited from model inputs.

Products contribute only static catalog metadata and missingness indicators. Retrospective sales/review summaries, payment fields with unknown checkout availability, and post-purchase fields are excluded from the strict model. Estimated delivery is treated as available at checkout and assessed with a separate no-estimate ablation. The delivery/location data is approximate: route distance uses ZIP-prefix coordinates, and the existing order-geo seller coordinate is the first-item seller for multi-seller orders.

## Model selection, calibration, and intervention policy

Compare the training-prior dummy, regularized logistic regression, random forest, HistGradientBoosting, LightGBM when installed, and XGBoost only if already available. Fit all imputation, missingness, encoding, scaling, and feature transforms on each training fold. Primary selection is validation average precision. Choose sigmoid calibration unless isotonic lowers validation Brier by more than the configured 1% relative requirement.

Freeze the capacity policies at the top 5%, 10%, and 20% of validation risk. The cost policy and sensitivity cases use explicitly hypothetical assumptions in `params.yaml`; negative expected value permits no intervention. Predicted risk identifies orders for review but does not establish that intervention prevents delay.

## Final evaluation checkpoint

Before opening test labels, save the final model and a manifest with model/data hashes, predictor list, split dates, calibration, thresholds, and validation metrics. Exercise JSON report serialization with synthetic examples first. Generate test predictions once and atomically save the prediction parquet, evaluation manifest, and guard marker before test metrics or plots. Reporting, scoring, plotting, MLflow registration, and DVC packaging consume saved predictions. Existing prediction/guard artifacts block new inference; reporting may resume from those saved rows without retraining or rerunning inference.
