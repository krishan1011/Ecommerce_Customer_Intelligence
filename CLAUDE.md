# E-Commerce Customer Intelligence & Recommendation Platform

## Project summary

Python 3.11 capstone using Olist data and Neon PostgreSQL. Database credentials are local in `.env`; the reproducible analysis pipeline consumes local parquet files under `data/processed`. Windows commands use `.venv\Scripts\python.exe`. Docker is not required for normal analysis.

## Project rules

- Customer identity is `customer_unique_id`.
- Revenue is `SUM(item price)` on delivered orders in the configured analysis window. Keep freight separate.
- The analysis window, valid statuses, random seed, horizon, snapshots, and economic assumptions belong in `params.yaml`, never as duplicated literals. Read credentials only from `.env`; never print or commit them.
- Use purged chronological train, validation, and test splits from `params.yaml`. Features at snapshot `T` use only information available before `T`.
- Fit imputers, scalers, and encoders on training data only and keep them inside sklearn Pipelines.
- Evaluate the reserved test split once, after the model, calibration, and threshold are frozen. If a documented implementation fix requires one more test run, preserve both runs and explain why. Do not tune from test results.
- Never report accuracy. Use PR-AUC, lift, calibration, and bootstrap confidence intervals. Metrics above 0.95 require a leakage audit.
- Label simulated results `SIMULATED` and state their assumptions.
- CI installs only `requirements-ci.txt`. Import heavy optional dependencies (`lightgbm`, `xgboost`, `shap`, `torch`, `transformers`, `mlflow`, `dvc`, `statsmodels`) lazily; tests for optional packages use `pytest.importorskip`. Add new CI-test dependencies to `requirements-ci.txt`.
- Mark database tests with `@pytest.mark.db`. Tests needing local data or model artifacts skip when those files are absent. Do not access Neon for local parquet-only phases.
- Before each commit or push, run `ruff check .`, `black --check .`, `pytest -q`, and `pytest -q -m "not db"`. When database access is explicitly prohibited, run the non-database suite and document that DB tests were excluded.
- Never commit data, models, `mlflow.db`, `mlruns`, logs, or secrets. Keep long-job output in `logs/` and poll the log.

## Key paths

- `params.yaml`: analysis, split, model, and economic parameters
- `.env`: local credentials; never display or commit
- `src/db.py`, `src/extract.py`: database and extraction utilities
- `src/features.py`: chronological snapshots, labels, and scoring features
- `src/churn.py`, `src/metrics_churn.py`, `src/actions.py`: churn model, evaluation, and action matrix
- `src/uplift.py`: experiment power analysis and explicitly simulated uplift
- `src/forecasting.py`, `src/metrics_forecast.py`: daily/weekly forecasting, rolling backtests, metrics, and saved forecast artifacts
- `src/delay.py`, `src/delay_features.py`, `src/metrics_delay.py`: order-level delivery-risk features, strict historical as-of joins, modeling, evaluation checkpoint, and risk policies
- `docs/delay_design.md`, `docs/delay_feature_dictionary.md`, `docs/model_card_delay.md`, `docs/phase12_findings.md`: Phase 12 protocol and results
- `data/processed/`: local intermediate parquet files
- `models/`, `metrics/`: generated model artifacts and metrics; do not commit generated model files
- `dvc.yaml`, `dvc.lock`: pipeline stages and reproducibility state
- `docs/`, `notebooks/`: findings, model cards, experiment design, and executed notebooks
- `tests/`: unit, data-contract, leakage, and marked database tests
- `docs/forecast_design.md`, `docs/phase11_findings.md`, `docs/model_card_forecast.md`: Phase 11 protocol, results, and intended use

## Status

- Phases 0-11 are complete. Phase 12 has a corrected development model only.
- July 2018 is permanently closed. Its single evaluation used misaligned seller priors and is retracted. Keep `docs/delay_holdout_receipt.json` and the frozen DVC checkpoint intact. Use `src.delay report` for saved results. Never use the July metrics to assess the replacement model. A new evaluation requires a separate untouched cohort and approval.
- Use `data/processed/delay/order_features_{train,val,test}.parquet` for Phase 12. Legacy files under `delay/features/` belong to the retracted run.
- Next: Phase 13 recommendation system.
