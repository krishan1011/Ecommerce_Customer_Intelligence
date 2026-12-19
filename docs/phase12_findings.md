# Phase 12 delivery risk audit

**July 2018 is closed. The original result is retracted.** Version 1 used pandas index alignment after seller/order deduplication. A retained item index could attach the global prior for another purchase. Matching those source indices to the original provenance timestamps identified 44,362 seller/order pairs across 44,052 orders with a prior containing at least one outcome at or after checkout. A further 11,174 pair indices lacked a match. Comparing microseconds with nanoseconds also produced empty rolling windows.

The repair aligns every prior by order and seller-pair index and compares all event times as nanoseconds. The corrected model has only development results. This review did not repeat July inference. The original artifacts are recoverable at Git revision `e88b994` using its DVC lock. Never combine the two versions.

## Source reconciliation and label rules

The local source contains 112,279 item rows and 98,353 distinct orders. Order aggregation sums item price once into merchandise revenue and freight separately. At order grain, 96,211 orders are delivered; 8 lack an actual customer-delivery timestamp, while none lack the estimate. The primary timestamp label is available on 96,203 delivered orders: 7,822 late (8.13%). The calendar-day sensitivity gives 6,531 late (6.79%); 1,291 timestamp-late orders arrived later than midnight on the promised calendar date. The SQL/Phase 6 timestamp definition remains primary.

## Maturity and splits

| Cohort | Purchase window | Candidate orders | Eligible | Late | Prevalence | Exclusion counts |
|---|---|---:|---:|---:|---:|---|
| Train | through 2018-02-28 | 58,493 | 56,697 | 4,045 | 7.13% | 1,441 non-delivered; 2 missing actual; 353 delivered on/after validation origin |
| Validation | 2018-04-01–2018-05-31 | 13,787 | 13,519 | 895 | 6.62% | 240 non-delivered; 28 delivered on/after test origin |
| Test | 2018-07-01–2018-07-31 | 6,273 | 6,156 | 276 | 4.48% | 114 non-delivered; 3 missing actual |

Train labels mature strictly before 2018-04-01, validation labels strictly before 2018-07-01, and test labels no later than the local observation cutoff 2018-10-17 13:22:46. March and June are purge/maturation gaps. The corrected run used only training and validation cohorts for fitting and selection.

The order-level check against `customer_orders.parquet` reconciles BRL 13,181,027.13 merchandise and BRL 2,192,092.88 freight separately. The 2,142 non-delivered orders have no supervised target. Zero delivered orders had an actual or estimated timestamp before purchase. Median elapsed time was 10.21 days. Same-state orders had 2,102 late deliveries in 34,615 (6.07%) against 5,720 in 61,588 (9.29%) across states. These rates reproduce Phase 6. Latest included outcomes occurred March 31, June 30 and October 2 respectively.

## Corrected development comparison

The table shows each family's best raw validation average precision. Training used five expanding folds for out-of-fold predictions, with labels filtered by actual availability. Imputation, encoding and scaling stay inside the fit pipeline. XGBoost was unavailable. The histogram grid now applies each requested configuration. Version 1 had inadvertently reused one setting three times.

| Model | PR-AUC | ROC-AUC | Lift at 10% | Raw Brier |
|---|---:|---:|---:|---:|
| Dummy | 0.0662 | 0.5000 | 0.98 | 0.06185 |
| LogisticRegression | 0.1591 | 0.7433 | 2.86 | 0.44737 |
| RandomForest | 0.1295 | 0.6850 | 2.27 | 0.21512 |
| HistGradientBoosting | 0.1751 | 0.7250 | 3.01 | 0.32223 |
| LightGBM | 0.1631 | 0.7234 | 3.02 | 0.30474 |

Histogram boosting won on validation average precision with 150 iterations, 15 leaves and learning rate 0.05. Its paired AP difference interval versus the strongest logistic candidate was [-0.0069, 0.0440], which includes zero. This comparison uses seven-day time blocks with 1,000 paired resamples. The intervals do not correct for candidate selection.

Logistic ablations used C = 1. The full feature set scored 0.1583 AP. Removing geography and routes lowered AP to 0.1131, removing seller history lowered it to 0.1486, and removing checkout promises lowered it to 0.1045. These comparisons depend on the checkout availability assumption.

## Calibration and action thresholds

An initial pooled sigmoid reversed the ranking. The corrected sigmoid estimates the slope within folds, then matches pooled prevalence. Mean forward Brier was 0.08039 for sigmoid and 0.08012 for isotonic. The rule requires isotonic to improve on sigmoid by more than 1%. The selected method was **sigmoid**. Validation Brier was 0.32223 raw, 0.09418 sigmoid and 0.09283 isotonic.

Calibrated validation PR-AUC was 0.1751 (95% block interval 0.1147 to 0.2395), ROC-AUC 0.7250 (0.6791 to 0.7750) and Brier 0.09418. Mean probability was 25.04% against 6.62% observed. The economic rule gave [[12419, 205], [808, 87]] in TN, FP / FN, TP order. Precision, recall and F1 were 0.298, 0.097 and 0.147. Zero is used for undefined precision.

The validation median (24.5324%) separates normal processing from monitoring. At the 90th percentile (36.4431%), suggest proactive logistics review or prioritize coordination across sellers. These descriptive bands do not authorize paid intervention.

## SIMULATED capacity policies

BRL 3 per review, BRL 30 avoidable loss and 25% effectiveness imply break-even risk of 40%. Net value below uses observed late captures times BRL 7.50 minus the review cost. Effects are hypothetical. None was measured in an experiment. The separate economic policy limits capacity to 10% and can choose zero interventions.

| Capacity | Orders | Late captured | Precision | Recall | Lift | SIMULATED net BRL |
|---|---:|---:|---:|---:|---:|---:|
| 5% | 676 | 156 | 23.08% | 17.43% | 3.49 | -858.00 |
| 10% | 1352 | 269 | 19.90% | 30.06% | 3.01 | -2,038.50 |
| 20% | 2704 | 448 | 16.57% | 50.06% | 2.50 | -4,752.00 |

At the 40.01% economic threshold, 292 orders qualified and 87 were late. Probability-based projected net was **SIMULATED +BRL 26.55**. Applying the same 25% assumption to the observed captures yields **SIMULATED -BRL 223.50**. The calibrated Brier score remained worse than the prior-only dummy. Avoid paid deployment.

Of 27 validation sensitivity cases, 15 led to at least one review. See `metrics/delay_economic_sensitivity.json` for probability-based expected value and label-based SIMULATED net value.

## Validation errors by segment

| Slice | Orders | Late | Observed | Mean risk | Brier | Fewer than 30 late |
|---|---:|---:|---:|---:|---:|---|
| state_relation=inter_state | 8133 | 695 | 8.55% | 27.76% | 0.1122 | No |
| state_relation=same_state | 5386 | 200 | 3.71% | 20.93% | 0.0670 | No |
| distance_bucket=100-500 km | 5309 | 272 | 5.12% | 25.47% | 0.0902 | No |
| distance_bucket=500-1000 km | 3372 | 223 | 6.61% | 27.55% | 0.1037 | No |
| distance_bucket=<=100 km | 2826 | 98 | 3.47% | 19.03% | 0.0586 | No |
| distance_bucket=>1000 km | 1944 | 296 | 15.23% | 28.06% | 0.1391 | No |
| distance_bucket=missing | 68 | 6 | 8.82% | 30.86% | 0.1266 | Yes |
| seller_group=multi_seller | 236 | 1 | 0.42% | 13.56% | 0.0228 | Yes |
| seller_group=single_seller | 13283 | 894 | 6.73% | 25.25% | 0.0954 | No |
| seller_history=established | 12919 | 851 | 6.59% | 25.01% | 0.0940 | No |
| seller_history=new | 600 | 44 | 7.33% | 25.63% | 0.0990 | No |
| customer_state=mg | 1528 | 110 | 7.20% | 26.60% | 0.1019 | No |
| customer_state=rj | 1617 | 108 | 6.68% | 27.58% | 0.1029 | No |
| customer_state=sp | 6135 | 230 | 3.75% | 21.70% | 0.0697 | No |
| primary_category=bed_bath_table | 1194 | 82 | 6.87% | 25.55% | 0.0963 | No |
| primary_category=computers_accessories | 864 | 45 | 5.21% | 23.51% | 0.0832 | No |
| primary_category=furniture_decor | 903 | 59 | 6.53% | 27.12% | 0.1035 | No |
| primary_category=health_beauty | 1275 | 116 | 9.10% | 25.49% | 0.1035 | No |
| primary_category=housewares | 892 | 56 | 6.28% | 25.25% | 0.0928 | No |
| primary_category=sports_leisure | 958 | 55 | 5.74% | 24.69% | 0.0865 | No |
| primary_category=watches_gifts | 1035 | 79 | 7.63% | 25.37% | 0.0995 | No |

Orders over 1,000 km had 15.23% observed lateness, compared with 3.47% within 100 km. The model overestimated both. Health and beauty had 116 late orders out of 1,275, while computers and accessories had 45 out of 864. These differences support checking local promises and delivery capacity before testing paid intervention.

Of 112 validation slices, 81 had fewer than 30 positives. Four had AP or ROC-AUC above 0.95. Multi-seller orders, Roraima, fashion male clothing and music each contained only one late order. An audit across the 250 distinct affected rows found no train/validation order overlap, no unavailable historical outcome, no immature label and no outcome or raw ID on the predictor allowlist. Extreme scores from a single late order are unreliable.

## Drivers

Validation permutation importance measures the mean change in average precision when one predictor is shuffled twice. The top five were `route_average_delivery_days` (0.0827), `estimated_delivery_days` (0.0741), `customer_state` (0.0195), `route_late_rate_last_30d` (0.0167), `distance_km` (0.0114). Correlated features share information. The notebook shows histogram Tree SHAP, logistic coefficients and examples of replacing one feature with its training reference. These are associations. The analysis cannot establish that changing one field would prevent delay.

## Evaluation record

MLflow development champion `delivery_delay_model` version 2, run `26e4f2b20fcb457287e76cb3c48f9646`. The registered alias denotes the best development candidate. The new score and seller summary files use validation only.

| Artifact | SHA-256 |
|---|---|
| Development model | `4fb83c387e471930e1ac5e8c5f0cb9cb295bcbe00103c01c5c730421d0262f64` |
| Validation predictions | `2c2ac3b09c8733531580c74f71658a94e3c50fa82b8f61fb663683b462285a30` |
| Retracted version 1 model | `dd3319067bb0899753f10c5b24ec2633985e18d680727856023fa7113e1fa21c` |
| Retracted July predictions | `8464b1a93236295287d1a57f181de411d504d2864a1f29cae3b8cc7879598d73` |

**Retracted historical record only.** The single July evaluation of version 1 had PR-AUC 0.0987 [0.0734, 0.1405], ROC-AUC 0.6384 [0.5917, 0.6931], Brier 0.04438, confusion matrix `[[5880, 0], [276, 0]]` and zero precision, recall and F1. The top 5%, 10% and 20% captured 42, 67 and 103 late orders. See `metrics/delay_test.json` for the archived slices. Leakage invalidates these estimates for deployment. A new independent cohort is required.
