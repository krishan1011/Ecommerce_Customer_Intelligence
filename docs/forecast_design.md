# Phase 11 forecast design

## Objectives and targets

Forecast daily finalized delivered-order counts and merchandise revenue, attributed to purchase date. Each order is collapsed to one order record before daily aggregation. Merchandise revenue is the sum of item `price`; freight is retained as a separate series. Historical delivery status is finalized retrospectively, so the delivered-order target has reporting lag: these forecasts describe finalized historical demand and are not a real-time order-intake forecast. Operational use requires waiting for delivery-status maturation or building a separate intake forecast.

The configured inclusive analysis window is 2017-01-01 through 2018-08-31. The Phase 5 extract manifest covers this full query window. Therefore dates with no qualifying delivered orders are recorded as observed zero-sales days; they are not missing observations. No target values are interpolated or carried forward. The continuous daily index uses every calendar day. Weekly summaries use Monday-through-Sunday bins (`W-SUN`), with the final week allowed to be partial.

## Frozen temporal protocol (written before model fitting)

Reserve 2018-08-04 through 2018-08-31 (28 complete days) as the final holdout. The model origin is 2018-08-03; observations on or before the origin can be used to fit. The holdout is evaluated once by `final_forecast_evaluation()` after validation selects models and interval residual quantiles.

Four expanding-window rolling origins are configured in `params.yaml`:

| Fold | Training ends | Validation dates for 7 days | 14 days | 28 days |
|---|---|---|---|---|
| 1 | 2018-04-11 | Apr 12–18 | Apr 12–25 | Apr 12–May 9 |
| 2 | 2018-05-09 | May 10–16 | May 10–23 | May 10–Jun 6 |
| 3 | 2018-06-06 | Jun 7–13 | Jun 7–20 | Jun 7–Jul 4 |
| 4 | 2018-07-04 | Jul 5–11 | Jul 5–18 | Jul 5–Aug 1 |

Every candidate uses the same origin and evaluation dates. All training windows are expanding and exceed the configured minimum 180 days. The 7- and 14-day metrics use the first 7 or 14 days of each same 28-day validation block. Hyperparameters and separate order/revenue champions are selected using the lowest mean validation MASE at horizon 28. The seasonal-naive model is the primary benchmark and remains eligible to win. Final holdout values do not select candidates, settings, or intervals.

## Leakage controls and forecasting methods

Baselines are last-value naive, repeat-last-seven-days seasonal naive, and a configured trailing moving average. Holt-Winters additive weekly seasonality (with and without damped trend), SARIMA weekly seasonality over the small configured order grid, HistGradientBoosting, and LightGBM are compared. Tree models are shallow and recursive: every later lag uses earlier predictions, never actual future observations. Lag and rolling features use only values before the forecast date. Calendar and Brazilian holiday features are known at the forecast origin. Negative predictions are clipped to zero.

MASE scaling uses only each fold's training history and its seven-day seasonal-naive difference. Zero denominators return unavailable MASE with a reason. Validation residual absolute-error quantiles are estimated separately by target and horizon and used to form nominal 80% and 95% intervals; bounds are clipped at zero and nested around the point forecast. They are empirical uncertainty summaries, not coverage guarantees. The short history and 28-day final holdout limit interval and model-comparison certainty. Paired model comparisons resample temporal blocks of seven consecutive errors.

## Known limits

The source contains about 20 months, enough to inspect weekly patterns but not yearly seasonality. Black Friday and spikes are descriptive calendar events, not stable annual patterns. Finalized delivery status introduces reporting lag, historical time-series data are short, and results should be reviewed before operational use. A forecast beyond the final source date is a historical end-of-dataset scenario, not a forecast of today's Olist demand.
