# CaliSenseAQ

[![tests](https://github.com/srikrishna719/calibration_lcs/actions/workflows/tests.yml/badge.svg)](https://github.com/srikrishna719/calibration_lcs/actions/workflows/tests.yml)

Python application for calibrating low-cost air quality sensor (LCS)
measurements against reference-grade data using a scientifically robust, reproducible
machine learning pipeline.

## Overview

The application supports:

- Uploading reference and sensor datasets as CSV or Excel (.xlsx, .xlsm, .xls)
- Running immediately with bundled sample datasets (7 days, 168 rows)
- Configurable preprocessing (7 missing-value strategies, outlier screening for both datasets)
- Time alignment with user-selectable resample frequency and merge strategy
- Optional cross-correlation lag detection (off by default; allowed only in
  `retrospective` evaluation mode, because it looks at the whole dataset)
- Comprehensive EDA with distribution, correlation, missing value, and anomaly analysis
- Training and comparing 6 calibration models (OLS, Multiple Linear Regression, Ridge,
  Lasso, Random Forest, XGBoost)
- Polynomial feature expansion (degree 2/3) and pairwise interaction terms
- Variable selection — preview engineered features, multiselect subset for training
- Hyperparameter auto-tuning via RandomizedSearchCV, nested inside each validation fold
- Calibration-specific metrics: RMSE, MAE, R², MAPE, Bias, Pearson r, Slope, Intercept
- Model explainability (feature importance for tree models, coefficients for linear)
- Multi-model comparison: scatter grid, time-series overlay, metrics bar chart
- Residual analysis: predicted vs actual, residual histogram, residual vs fitted, Q-Q plot
- Guards against predictors that cannot be used in practice — reference-instrument
  channels, and derived columns that reconstruct the target or a reference reading
- Explicit handling of repeated timestamps, so a multi-device file is reduced to one
  series deliberately rather than by silently keeping an arbitrary row
- Scaling applied inside the model, so it is fit per training fold and travels with
  the exported `.pkl`
- Applying a trained calibration to new sensor data that was never co-located with
  the reference
- In-app README tab (read-only, with a Markdown download)
- Export outputs: compact/full calibrated CSVs, model `.pkl`, selected/all-model metrics
  JSON, config YAML/JSON, research report and model summary PDFs, metadata JSON and
  `project_run.json`
- **Inline tooltips & captions** on every widget across all pipeline steps
- **📚 Model Reference Guide** — one tab per model with formula, algorithm description, and hyperparameter table
- Full user control over every pipeline parameter

## Structure

```
streamlit_app.py           — Streamlit entry point (runs calisenseaq/ui/app.py)
pyproject.toml             — Package metadata and dependencies
src/calisenseaq/
  modules/
    data_loader.py         — CSV load, timestamp parse, timezone normalization
    preprocessing.py       — IQR/z-score outlier removal; ffill/bfill/interpolate/interpolate_ffill imputation
    alignment.py           — Resample, cross-correlation lag detection, inner/nearest merge
    eda.py                 — Distributions, correlation heatmap, missing-value heatmap, time-series, anomalies
    feature_engineering.py — Lag, rolling, time features; polynomial expansion; pairwise interactions
    leakage.py             — Pairwise detection of predictors encoding the target or a reference channel
    exporter.py            — CSV/JSON/YAML/pickle serialization with provenance metadata
    plots.py               — Plotting utilities (scatter, multi-model grid, residual diagnostics)
  models/
    model_registry.py      — Supported regressors with parameter overrides
    train.py               — Time-aware split, TimeSeriesSplit CV, feature importance, RandomizedSearchCV
    predict.py             — Prediction helpers
  evaluation/
    metrics.py             — Full calibration metric suite
    comparator.py          — Ranked leaderboard with all metrics
  pipeline/
    run_pipeline.py        — 6-stage orchestrator (load → preprocess → align → EDA → model → export)
  ui/
    app.py                 — 14-step Streamlit workflow
    theme.py               — Light/dark palettes and the CSS block
    model_guide.py         — Per-model reference content shown on the Modelling step
  config/
    default.yaml           — Full pipeline configuration
    validation.py          — Fills missing sections from defaults; rejects unusable values by name
  sample_data/
    reference_dataset.csv         — 7-day reference-grade demo dataset (168 rows)
    low_cost_sensor_dataset.csv   — 7-day LCS demo dataset (168 rows)
docs/
  development_history.md        — Phases, version record and architecture diagrams
  versions/v0_plan.md … v5_plan.md — Detailed implementation plans per version
```

## Supported Models

| Model | Type | Hyperparameters (UI-exposed) |
|---|---|---|
| OLS Regression | Simple linear calibration on **one** sensor column (statsmodels): p-values, standard errors, t-statistics | `training.ols_predictor` |
| Multiple Linear Regression | Linear on **all** selected predictors, e.g. the sensor reading plus temperature and humidity (statsmodels, same statistics) | — |
| Ridge Regression | Regularised linear | `alpha` |
| Lasso Regression | Sparse linear | `alpha` |
| Random Forest | Ensemble (bagging) | `n_estimators`, `max_depth` |
| XGBoost | Ensemble (boosting) | `n_estimators`, `max_depth`, `learning_rate` |

> OLS Regression's single predictor defaults to the sensor's own reading of the target,
> found by name (for target `pm25`, the shortest `sensor_*` column containing `pm25`,
> e.g. `sensor_pm25_raw`). Choose another on the Modelling step or set
> `training.ols_predictor`.
>
> XGBoost is optional — gracefully skipped if not installed.

## Install

From a clone of this repository:

```bash
pip install -e .              # add ".[xgboost]" for the optional XGBoost model
```

## Run

```bash
streamlit run streamlit_app.py
```

## Tests

```bash
pip install -e ".[test]"
pytest                      # full suite
pytest -m "not slow"        # skip the multi-model pipeline runs
pytest -m realdata          # only the 2025 co-location tests (skipped if data/ is absent)
```

## Workflow (14 steps)

Steps 11, 12 and 14 appear in Advanced mode only.

1. **Upload Data** — Upload CSVs or use bundled samples; configure timestamp/target columns; resolve repeated timestamps if the file holds several devices
2. **Preprocessing** — Missing-value strategy, outlier method and threshold, independently for reference and sensor
3. **Alignment** — Resample frequency, aggregation, merge strategy; lag detection results and any non-numeric columns dropped
4. **EDA** — Distributions, correlations, missing values, time-series, anomalies
5. **Variable Selection** — Choose target and predictors; reference channels and target-encoding columns are excluded by default, with an explicit opt-in
6. **Feature Engineering** — Lag, rolling, polynomial, interaction and time features
7. **Normalization** — Choose a scaler and preview its effect; the scaler itself is fit inside the model
8. **Modelling** — Select models, set hyperparameters or enable nested auto-tuning, optionally restrict the feature subset, train
9. **Validation & Results** — Leaderboard, metrics, explainability, multi-model comparison
10. **Apply Calibration** — Apply the trained model to new sensor data
11. **Statistical Diagnostics** — OLS coefficient table, VIF, Shapiro-Wilk *(Advanced)*
12. **Residual Analysis** — Residual vs fitted, histogram, Q-Q plot *(Advanced)*
13. **Export** — Calibrated CSVs, model `.pkl`, metrics JSON, all-model metrics JSON, research report and model summary PDFs, config YAML/JSON, metadata JSON, `project_run.json`
14. **README** — This README, read-only, with a download *(Advanced)*


## Calibration Metrics

| Metric | Description |
|--------|-------------|
| RMSE | Root mean squared error |
| MAE | Mean absolute error |
| R² | Coefficient of determination |
| MAPE | Mean absolute percentage error |
| Bias | Mean error (predicted − actual) |
| Pearson r | Correlation coefficient |
| Slope | OLS fit slope (ideal = 1.0) |
| Intercept | OLS fit intercept (ideal = 0.0) |

## Version History

Development started in April 2026. Each date below is the day the work reached this
repository.

| Published | Version | Theme |
|---|---|---|
| 2026-12-06 | v7.0 | Installable `calisenseaq` package, CI on three OSes, contributor guide, OLS Regression as the one-predictor calibration line |
| 2026-12-06 | v6.1 | Leakage hardening (fold-local outlier clipping, lag and merge guards), apply calibration to new data, BSD-3-Clause license |
| 2026-09-06 | v6.0 | Scientific correctness: scaling and tuning inside each fold, leakage screens, duplicate-timestamp handling, pytest suite |
| 2026-08-09 | v5.2 | Supervisor review: CaliSenseAQ branding, Basic/Advanced modes, researcher PDF, real 2025 data |
| 2026-07-11 | v5.1 | Light/dark theme toggle |
| 2026-07-02 | v5.0 | 13-step research workbench: statsmodels OLS, diagnostics, normalization step, downloads, PDF, `project_run.json` |
| 2026-06-19 | v2.0 – v4.0 | Multi-step guided workflow, EDA, time-aware validation, tuning, tooltips, Model Reference Guide (v3.0 and v4.0 were completed locally on 2026-05-15 and 2026-06-13) |
| 2026-04-20 | v2.0 foundation | Modular config-driven core with a single-page Streamlit UI |
| before 2026-04-20 | v0.0, v1.0 | Prototype; no git record |

See [CHANGELOG.md](CHANGELOG.md) for the details, and
[docs/development_history.md](docs/development_history.md) for the development
phases and the architecture-evolution diagrams.

## Notes

- `xgboost` is optional. If unavailable, the remaining models still work.
- The reference target column is not normalized, so calibrated predictions stay in native units.
- When a scaler is selected, the exported `model.pkl` is a scikit-learn `Pipeline`
  containing it, so the model applies to raw sensor readings directly.
- Auto-tuning searches inside each validation fold, so tuned metrics stay honest; it
  costs roughly one extra search per fold.
- Residuals are `predicted - actual` throughout.
- MAPE excludes reference values below 1 ug/m3, where a percentage reflects the
  near-zero denominator rather than the model; the excluded share is reported
  alongside it. Judge low-concentration performance by RMSE or MAE.
- Outlier removal drops a row when any screened column flags it, so the loss grows
  with column count. The Preprocessing step breaks down what each column
  contributes; `preprocessing.outlier_columns` narrows the screen.
- A partial config file is completed from the packaged defaults, so it only needs
  the settings you want to override. Unknown top-level sections are reported as
  likely typos rather than silently ignored.
- Alignment resamples both series and merges them. Cross-correlation lag detection
  runs only when `alignment.max_lag_steps` > 0 and `training.evaluation_mode` is
  `retrospective`.
- All exports include provenance metadata for reproducibility.
- The UI provides full control over every pipeline parameter at each step.
- Lag feature count is validated against dataset size to prevent data leakage warnings.

## Contributing and support

Questions, bug reports and contributions are welcome. See
[CONTRIBUTING.md](CONTRIBUTING.md) for how to get help, report a problem, and set up a
development environment. Everyone taking part is expected to follow the
[Code of Conduct](CODE_OF_CONDUCT.md).

## License

CaliSenseAQ is released under the BSD 3-Clause License. See [LICENSE](LICENSE).
