# Model card: time-series orders and merchandise revenue

## Intended use

These models provide daily planning scenarios for the historical Olist data window ending 2018-08-31. They do not forecast current demand. The target is retrospective delivered-order volume, assigned to purchase date after delivery status is finalized. That introduces reporting lag, so these models are unsuitable as real-time order-intake forecasts without a separate, mature-label process.

## Data

- Window: 2017-01-01 through 2018-08-31, 608 complete daily rows.
- Grain: order-level aggregation from `customer_orders`; item-grain `orders_clean` independently reconciles counts, price, freight, and item totals.
- Targets: distinct delivered orders by purchase date and sum of item prices (merchandise revenue). Freight is separate.
- Empty days inside the extracted complete window are zero-sales days. No target interpolation or future fill is used.
- Weekly periods run Monday through Sunday. First and last weeks may be partial.

## Methods and leakage controls

Candidate families include naive, seasonal naive (last seven-day pattern), trailing moving average, additive weekly Holt-Winters with optional damped trend, small-grid weekly SARIMA, HistGradientBoosting and LightGBM. Tree features use lags and shifted rolling statistics; multi-step forecasts are recursive and use prior predictions for later lags. Calendar and Brazilian holiday features are known at forecast origin. Negative points and interval lower bounds are clipped at zero.

Four expanding rolling origins (2018-04-11, 2018-05-09, 2018-06-06, 2018-07-04) evaluate identical 7-, 14-, and 28-day blocks. The final 28 days (2018-08-04 through 2018-08-31) are held out from selection. Hyperparameters and champions are selected using mean validation MASE at 28 days; MASE scaling comes from the corresponding fold's training history. Validation residual quantiles by target and horizon day form nominal 80% and 95% intervals.

## Selected models and evaluation

| Target | Champion | Mean validation MASE at 28d | Final holdout MAE | WAPE | MASE |
|---|---|---:|---:|---:|---:|
| Delivered orders | seasonal_naive | 1.655 | 96.75 | 49.8% | 2.817 |
| Merchandise revenue | hist_gradient_boosting | 1.340 | 11584.35 BRL | 45.1% | 2.018 |

Observed holdout interval coverage was 57.1%/67.9% for orders and 46.4%/53.6% for revenue (nominal 80%/95%). Coverage was below nominal on the short holdout. Intervals are empirical, not guarantees.

**Evaluation exception:** final holdout evaluation ran three times during DVC recovery because a reporting-only tuple-key JSON serialization bug caused stage failures. Validation selection and forecast settings stayed fixed. The latest saved predictions and the repeat count are documented in `phase11_findings.md`; no further evaluation or model/preprocessing/interval edits are intended.

## Limitations

The series covers about 20 months. It supports weekly patterns but not annual seasonality. Only two Black Fridays appear. The final holdout is 28 days and temporal bootstrap intervals are uncertain. Residual autocorrelation remains. Finalized-delivery reporting lag is inherent in the target. Treat the future 28-day outputs as historical backcasts/scenarios, not present-day forecasts.

## Artifacts and monitoring

DVC tracks daily/weekly series, rolling and holdout predictions, production scenario forecasts, and forecast metrics. `models/forecast_orders.joblib` and `models/forecast_revenue.joblib` load without any database connection. MLflow champion aliases are `3` (orders) and `3` (revenue). Monitor WAPE, bias, interval coverage, label maturation lag and weekly residual autocorrelation when later data becomes available.
