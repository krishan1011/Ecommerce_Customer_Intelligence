# Phase 11 findings: daily orders and revenue forecasting

## Data and reconciliation

The local-only series covers **2017-01-01 through 2018-08-31**: 608 continuous daily rows and 88 Monday-to-Sunday weekly bins (first/last are partial). It contains **96,211 delivered orders**, **109,880 items**, BRL **13,181,027.13** merchandise revenue, and BRL **2,192,092.88** freight. These match Phase 4/5 delivered-order, merchandise and freight totals exactly. Merchandise revenue is item price; freight is separate. The Phase 5 order-grain table was reconciled against Phase 6 item-grain orders before aggregation. Orders were never joined into multiple item rows for counting.

The complete extraction window is observed; days with no qualifying purchases are genuine zeros. Targets are not interpolated. `average_order_value` is missing on zero-order dates because it is undefined. Weekly unique customers are counted distinctly by week. The target uses purchase date and finalized delivered status, so it is retrospective and has delivery-status reporting lag; this should not be treated as a real-time order-intake forecast.

## Frozen rolling-origin design

The four expanding training origins were **2018-04-11, 2018-05-09, 2018-06-06, and 2018-07-04**. Each origin forecasts the next 7, 14, and 28 days, using identical dates for all models. The 28-day validation blocks end by 2018-08-01. The final holdout is 2018-08-04 through 2018-08-31 (origin 2018-08-03), with minimum training history 180 days. Model selection uses mean validation MASE at 28 days. MASE scaling uses the training history for that fold only. All selected validation means remained above 1, indicating error higher than the training seasonal-naive scaling reference.

## Validation comparison

Tables show fold mean ? standard deviation. WAPE and sMAPE are proportions. Full fold-by-fold output is in `data/processed/forecasting/backtest_predictions.parquet`; exact dates and summarized mean/SD are in `model_comparison.csv`.

### Delivered Orders
#### 7-day horizon

| Model | MAE | RMSE | WAPE | sMAPE | MASE | Bias |
|---|---:|---:|---:|---:|---:|---:|
| holt_winters (False) | 44.294 ? 21.758 | 49.164 ? 21.716 | 0.244 ? 0.213 | 0.219 ? 0.157 | 1.369 ? 0.662 | 16.201 ? 43.278 |
| holt_winters_damped (True) | 43.898 ? 19.107 | 48.560 ? 19.204 | 0.238 ? 0.193 | 0.216 ? 0.143 | 1.357 ? 0.582 | 13.430 ? 41.995 |
| moving_average (28) | 53.585 ? 17.613 | 62.457 ? 17.345 | 0.282 ? 0.192 | 0.259 ? 0.136 | 1.658 ? 0.541 | -0.527 ? 51.650 |
| sarima ((1, 0, 0)) | 52.876 ? 8.695 | 65.601 ? 12.545 | 0.266 ? 0.120 | 0.256 ? 0.086 | 1.639 ? 0.291 | -18.353 ? 51.332 |
| sarima ((1, 1, 0)) | 55.987 ? 34.862 | 64.124 ? 33.641 | 0.319 ? 0.323 | 0.270 ? 0.215 | 1.728 ? 1.057 | 42.680 ? 46.411 |

#### 14-day horizon

| Model | MAE | RMSE | WAPE | sMAPE | MASE | Bias |
|---|---:|---:|---:|---:|---:|---:|
| holt_winters (False) | 48.861 ? 30.203 | 56.951 ? 33.584 | 0.239 ? 0.146 | 0.229 ? 0.133 | 1.521 ? 0.961 | 25.320 ? 42.633 |
| holt_winters_damped (True) | 47.464 ? 28.024 | 55.598 ? 30.837 | 0.231 ? 0.132 | 0.222 ? 0.121 | 1.478 ? 0.894 | 21.197 ? 41.562 |
| moving_average (28) | 51.434 ? 14.547 | 59.079 ? 15.809 | 0.256 ? 0.108 | 0.251 ? 0.093 | 1.594 ? 0.459 | 7.009 ? 28.619 |
| sarima ((1, 0, 0)) | 50.802 ? 11.452 | 63.937 ? 10.850 | 0.249 ? 0.076 | 0.251 ? 0.074 | 1.575 ? 0.373 | -25.884 ? 32.738 |
| sarima ((1, 1, 0)) | 67.935 ? 36.294 | 78.278 ? 40.722 | 0.338 ? 0.200 | 0.307 ? 0.159 | 2.109 ? 1.146 | 54.777 ? 46.180 |

#### 28-day horizon

| Model | MAE | RMSE | WAPE | sMAPE | MASE | Bias |
|---|---:|---:|---:|---:|---:|---:|
| holt_winters (False) | 57.100 ? 46.975 | 65.807 ? 49.824 | 0.282 ? 0.253 | 0.257 ? 0.195 | 1.784 ? 1.499 | 26.998 ? 62.701 |
| holt_winters_damped (True) | 56.198 ? 42.919 | 65.015 ? 45.179 | 0.277 ? 0.232 | 0.255 ? 0.184 | 1.755 ? 1.371 | 20.151 ? 61.684 |
| moving_average (28) | 54.716 ? 18.015 | 63.405 ? 19.860 | 0.264 ? 0.105 | 0.263 ? 0.094 | 1.700 ? 0.586 | 5.518 ? 32.911 |
| sarima ((1, 0, 0)) | 60.123 ? 20.810 | 72.943 ? 22.970 | 0.281 ? 0.075 | 0.301 ? 0.090 | 1.864 ? 0.662 | -41.005 ? 30.454 |
| sarima ((1, 1, 0)) | 74.521 ? 51.936 | 86.502 ? 54.341 | 0.368 ? 0.284 | 0.325 ? 0.197 | 2.323 ? 1.663 | 56.658 ? 64.685 |

### Merchandise Revenue
#### 7-day horizon

| Model | MAE | RMSE | WAPE | sMAPE | MASE | Bias |
|---|---:|---:|---:|---:|---:|---:|
| holt_winters (False) | 6562.209 ? 2582.328 | 7637.764 ? 2630.016 | 0.243 ? 0.178 | 0.234 ? 0.144 | 1.185 ? 0.443 | 59.702 ? 6929.203 |
| holt_winters_damped (True) | 6578.046 ? 2550.460 | 7650.429 ? 2646.067 | 0.242 ? 0.171 | 0.234 ? 0.141 | 1.188 ? 0.437 | -256.431 ? 6937.181 |
| moving_average (28) | 8431.087 ? 2632.298 | 10257.963 ? 2769.285 | 0.303 ? 0.192 | 0.284 ? 0.141 | 1.530 ? 0.470 | -1053.827 ? 8315.939 |
| sarima ((1, 0, 0)) | 9053.115 ? 2222.892 | 10850.858 ? 3274.073 | 0.300 ? 0.077 | 0.308 ? 0.053 | 1.648 ? 0.415 | -4955.212 ? 8553.622 |
| sarima ((1, 1, 0)) | 8454.092 ? 4338.031 | 9878.866 ? 3868.554 | 0.333 ? 0.315 | 0.288 ? 0.214 | 1.526 ? 0.753 | 3379.432 ? 8219.643 |

#### 14-day horizon

| Model | MAE | RMSE | WAPE | sMAPE | MASE | Bias |
|---|---:|---:|---:|---:|---:|---:|
| holt_winters (False) | 6921.357 ? 3034.860 | 8502.979 ? 3321.802 | 0.233 ? 0.096 | 0.235 ? 0.089 | 1.262 ? 0.569 | 1814.435 ? 4929.742 |
| holt_winters_damped (True) | 6850.503 ? 2775.343 | 8402.352 ? 3054.885 | 0.231 ? 0.089 | 0.234 ? 0.084 | 1.248 ? 0.520 | 1315.281 ? 4852.946 |
| moving_average (28) | 7504.764 ? 1701.496 | 9228.227 ? 1750.136 | 0.253 ? 0.067 | 0.256 ? 0.064 | 1.368 ? 0.328 | 483.994 ? 3343.187 |
| sarima ((1, 0, 0)) | 8229.988 ? 1106.373 | 10259.219 ? 1359.737 | 0.276 ? 0.038 | 0.289 ? 0.049 | 1.500 ? 0.231 | -5357.702 ? 4265.843 |
| sarima ((1, 1, 0)) | 9203.543 ? 4069.128 | 10919.255 ? 4005.710 | 0.315 ? 0.153 | 0.300 ? 0.128 | 1.676 ? 0.752 | 5375.810 ? 6304.027 |

#### 28-day horizon

| Model | MAE | RMSE | WAPE | sMAPE | MASE | Bias |
|---|---:|---:|---:|---:|---:|---:|
| holt_winters (False) | 7775.665 ? 4876.208 | 9139.808 ? 5037.245 | 0.265 ? 0.176 | 0.255 ? 0.141 | 1.422 ? 0.914 | 2505.549 ? 7029.901 |
| holt_winters_damped (True) | 7675.694 ? 4319.920 | 9036.957 ? 4438.139 | 0.262 ? 0.157 | 0.255 ? 0.130 | 1.402 ? 0.810 | 1637.842 ? 6853.787 |
| moving_average (28) | 7686.934 ? 1899.308 | 9282.581 ? 1909.219 | 0.259 ? 0.071 | 0.261 ? 0.064 | 1.403 ? 0.368 | 741.284 ? 3398.967 |
| sarima ((1, 0, 0)) | 9018.508 ? 2651.558 | 11018.206 ? 2832.302 | 0.298 ? 0.065 | 0.323 ? 0.084 | 1.645 ? 0.508 | -6864.360 ? 3380.598 |
| sarima ((1, 1, 0)) | 9727.052 ? 5731.849 | 11316.339 ? 5722.896 | 0.331 ? 0.207 | 0.309 ? 0.153 | 1.778 ? 1.076 | 5978.108 ? 7424.987 |


### Selected champions

- **Orders:** seasonal_naive; mean validation 28-day MASE 1.655.
- **Merchandise revenue:** hist_gradient_boosting; mean validation 28-day MASE 1.340.

### Fold-by-fold selected-model 28-day validation

| Target | Model | Horizon | Origin | MAE | RMSE | WAPE | sMAPE | MASE |
|---|---|---:|---|---:|---:|---:|---:|---:|
| delivered_orders | seasonal_naive | 28 | 2018-04-11 | 36.50 | 48.18 | 0.149 | 0.154 | 1.151 |
| delivered_orders | seasonal_naive | 28 | 2018-05-09 | 94.07 | 116.72 | 0.489 | 0.419 | 2.976 |
| delivered_orders | seasonal_naive | 28 | 2018-06-06 | 32.68 | 43.93 | 0.159 | 0.171 | 0.985 |
| delivered_orders | seasonal_naive | 28 | 2018-07-04 | 49.50 | 60.60 | 0.245 | 0.259 | 1.508 |
| merchandise_revenue | hist_gradient_boosting | 28 | 2018-04-11 | 9839.31 | 11729.64 | 0.288 | 0.304 | 1.842 |
| merchandise_revenue | hist_gradient_boosting | 28 | 2018-05-09 | 7057.79 | 8912.22 | 0.247 | 0.246 | 1.308 |
| merchandise_revenue | hist_gradient_boosting | 28 | 2018-06-06 | 5533.45 | 7006.76 | 0.195 | 0.199 | 0.986 |
| merchandise_revenue | hist_gradient_boosting | 28 | 2018-07-04 | 6902.83 | 8214.31 | 0.242 | 0.257 | 1.224 |

### Paired temporal block bootstrap versus seasonal naive

Seven-day temporal blocks were resampled jointly on matched origins and dates; the table reports candidate minus seasonal-naive MAE. Intervals include zero for the selected revenue model and most candidates, so its validation advantage is uncertain. Orders retain seasonal naive by the configured MASE selection rule.

| Target | Candidate | MAE difference vs seasonal naive | 95% paired block-bootstrap CI | Verdict |
|---|---|---:|---:|---|
| delivered_orders | naive (None) | 20.39 | [8.81, 34.08] | seasonal naive lower MAE |
| delivered_orders | moving_average (28) | 1.53 | [-10.82, 11.53] | no clear paired difference |
| delivered_orders | holt_winters (False) | 3.91 | [-4.05, 13.67] | no clear paired difference |
| delivered_orders | holt_winters_damped (True) | 3.01 | [-4.39, 11.03] | no clear paired difference |
| delivered_orders | hist_gradient_boosting (None) | 2.70 | [-14.84, 20.66] | no clear paired difference |
| delivered_orders | lightgbm (None) | 8.79 | [-10.47, 27.72] | no clear paired difference |
| delivered_orders | sarima ((1, 0, 0)) | 6.94 | [-20.77, 29.67] | no clear paired difference |
| delivered_orders | sarima ((1, 1, 0)) | 21.33 | [10.26, 34.96] | seasonal naive lower MAE |
| merchandise_revenue | naive (None) | 1138.72 | [-81.28, 2687.44] | no clear paired difference |
| merchandise_revenue | moving_average (28) | -721.16 | [-2301.44, 646.07] | no clear paired difference |
| merchandise_revenue | holt_winters (False) | -632.43 | [-1455.61, 416.82] | no clear paired difference |
| merchandise_revenue | holt_winters_damped (True) | -732.40 | [-1425.00, 50.83] | no clear paired difference |
| merchandise_revenue | hist_gradient_boosting (None) | -1074.75 | [-3626.87, 1159.86] | no clear paired difference |
| merchandise_revenue | lightgbm (None) | -1046.58 | [-3618.71, 1044.65] | no clear paired difference |
| merchandise_revenue | sarima ((1, 0, 0)) | 610.42 | [-2855.01, 3613.61] | no clear paired difference |
| merchandise_revenue | sarima ((1, 1, 0)) | 1318.96 | [51.71, 3137.37] | seasonal naive lower MAE |

## Final holdout (evaluation repeated during pipeline recovery)

**Process exception:** the dedicated final holdout evaluator was called three times because DVC stage attempts completed forecasting but failed while serializing a tuple-key weekday summary. No final metrics were used to select models or settings. The selected validation champions remained seasonal naive for orders and HistGradientBoosting for revenue on all attempts. The first two saved holdout prediction files had the same SHA-256 (`D42217961B5193C43341AE356C251BB9B8E6BBEFE488D0AA2CE7E89E40D56410`); the latest saved Parquet has SHA-256 `08691A8D036C1DAB24613924392F69CC55B5A68E3D50D22EDC3B87012667DFFF`. Reported metrics below are recomputed from the latest saved predictions. No further holdout evaluation or model, feature, or interval changes are planned.

| Target | Champion | MAE | RMSE | WAPE | sMAPE | MASE | Bias | Aggregate error | 80% coverage / width | 95% coverage / width |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| delivered_orders | seasonal_naive | 96.75 | 137.33 | 49.8% | 53.8% | 2.817 | 69.96 | 1,959.00 (36.0%) | 57.1% / 158.03 | 67.9% / 205.24 |
| merchandise_revenue | hist_gradient_boosting | 11,584.35 | 15,231.20 | 45.1% | 55.5% | 2.018 | 4,471.22 | 125,194.04 (17.4%) | 46.4% / 20,247.77 | 53.6% / 24,263.27 |

The order champion's 28-day absolute aggregate error was 1,959 orders; revenue's was BRL 125,194.04. The holdout is short and the observed nominal interval coverages were below their nominal 80%/95% levels, so these intervals under-cover on this small block and must not be described as guaranteed coverage.

## Future historical scenario and diagnostics

Forecasts begin 2018-09-01, the day after the source window; they are historical end-of-dataset scenarios, not current Olist forecasts.

| Target | 7 days | 14 days | 28 days |
|---|---:|---:|---:|
| Delivered orders | 258 | 516 | 1,032 |
| Merchandise revenue (BRL) | 65,489.60 | 143,946.08 | 311,090.96 |

Daily forecasts use horizon-day-specific validation residual quantiles. Weekly point totals reconcile to daily points; daily interval endpoints are not summed into weekly confidence intervals. Diagnostics in `metrics/forecast.json` include STL period-7 components, 14 lags of ACF/PACF, ADF/KPSS tests and Ljung-Box residual tests. Ljung-Box p-values were 5.3e-14 for orders and 1.43e-05 for revenue, indicating residual autocorrelation remains. There are only about 20 months of data; yearly seasonality and long-run forecasts are unsupported. Spike and Black Friday plots are descriptive, with only two Black Fridays observed.

## Artifacts, tracking, and limitations

- Forecast MLflow runs: orders `59404921c86c4183b286f857112e6c64` and revenue `ba3afba2e32f4a79a50cd02055e62475`.
- Registered champions: `orders_forecast_model` version 3 and `revenue_forecast_model` version 3.
- MLflow also contains 18 target/model rolling-validation runs plus one comparison-artifact run. The per-candidate run IDs are in `metrics/forecast.json`; comparison tables, fold predictions, warnings, and figures are logged as artifacts.
- Forecast parquet files are Pandera-validated; reusable forecasts can be loaded from joblib without Neon.
- Order target is finalized delivery status attributed to purchase date, with delayed reporting. Treat demand as historical and conditional on this retrospective labeling.
- Results do not force advanced methods to beat baselines. The validation winners have high MASE and holdout errors; use conservative planning buffers and monitor future data before operational use.
