# CaliSenseAQ — Version Changelog

> **Repository**: https://github.com/srikrishna719/calibration_lcs  
> **Project**: CaliSenseAQ (earlier working name: Air Quality Sensor Calibration Lab)  
> **Purpose**: Research-grade ML pipeline for calibrating low-cost air quality sensors against reference-grade measurements.

> **About the dates.** Development started in April 2026, and the repository was
> created on 2026-04-20. Version dates come from the planning documents. Where a
> version was developed locally and published later, its section gives both dates,
> with the commit that published it.
>
> v5.1 to v6.1 were numbered on 2026-12-06, after the work was published. Their
> dates are the dates the work was pushed.
>
> [`docs/development_history.md`](docs/development_history.md) has the full
> record: phases, architecture diagrams and the evidence for each date.

---

## v7.1 — Correctness fixes and clearer diagnostics *(2026-12-11)*

Commits `aa19fe1` to `d503d98`, after the v7.0 tag. No import paths or config
keys change.

### Fixed
- **The hosted app no longer breaks when a deploy changes the package.**
  Streamlit Cloud pulls new commits into the running process, but it only
  reloads code in the entry file's folder (`ui/`), so the package in `src/` kept
  its old modules and v7.0's new imports failed until a reboot.
  `streamlit_app.py` now reloads the package when its source files change
  (`ui/source_reload.py`). A session that trained before the update gets a note
  to retrain, because its old model objects can no longer be exported.
- **The results view describes Holdout's final model correctly.** It said full
  fitted predictions come from a model refit on all rows. With Holdout the
  model is fitted on the training split only, so those predictions are
  in-sample except for the held-out test rows.
- **Exports record the version that produced them.** The metadata JSON,
  `project_run.json`, the all-model metrics report and both PDF reports said
  "v5.0" whatever the running version. They now use `__version__`, and the two
  JSON files add a `software_environment` block with the Python version and the
  versions of numpy, pandas, scikit-learn, scipy, statsmodels, xgboost and
  streamlit.
- **An unknown model name is an error, not a silent skip.** A typo in
  `training.selected_models` (say `ridgee`) used to drop that model from the
  comparison without a word. Config validation and training now stop with a
  message listing the supported names. XGBoost is still skipped quietly when
  the package is not installed, because it is a supported model, not a typo.
- **The Preprocessing outlier breakdown shows again.** It appeared only when
  rows were removed, and since outliers became kept and clipped per fold that
  count is always 0, so the panel never showed. It now appears when rows are
  flagged, says "flagged" rather than "removed", and states what training does
  with the flags: sensor predictor values are clipped to bounds learned on each
  training fold, and the reference settings do not affect the model.

### Added
- **Statistical Diagnostics explains its numbers.** The coefficient table now
  says which rows the final model was fitted on, and that its classical
  standard errors assume independent errors, which time-series errors rarely
  are, so its p-values are optimistic. The Shapiro-Wilk result says it tests
  the validation residuals, how many, and that large samples flag even
  harmless departures from normality.
- **Apply Calibration warns when the new file's time step differs from
  training's.** Nothing is resampled at deployment, so a file at a different
  interval would be calibrated with lag and rolling features spanning different
  lengths of time. The typical (median) step of each is compared, and a gap of
  more than 25% either way is reported along with the interval to resample to.
  The file is still calibrated.

### Documentation
- **README: a Limitations section.** It covers the slight optimism of the
  winning model's score, Holdout's training-split-only model, row-count lag and
  rolling windows, the whole-series target-encoding screen, classical standard
  errors, what Apply Calibration leaves to the user, and ranking by one metric.
- **README: the outlier note matches the code.** It said outlier rows are
  dropped. They are kept, and predictor values are clipped to bounds learned on
  each training fold.
- **The model guide lists the linear models' real settings** (`68a68e3`). It
  showed scikit-learn's `fit_intercept` and `positive`, but OLS and Multiple
  Linear Regression are fitted with statsmodels, always with an intercept and
  no hyperparameters. Their one setting is `training.ols_predictor`.

---

## v7.0 — Installable package, CI and a distinct OLS model *(2026-12-06)*

Commits `ccb49a0` onward. The major version changes because every import path
changed.

### Changed — breaking
- **The code is the installable `calisenseaq` package** under `src/` (`ccb49a0`).
  Imports change from `modules.…` to `calisenseaq.modules.…`. Install with
  `pip install -e .`; `pyproject.toml` declares the dependencies, the optional
  `xgboost` and `test` extras, and packages the default config and sample data.
- **OLS Regression is fitted on one sensor column** (`5a44d5e`), the classic
  calibration line, while Multiple Linear Regression uses every selected
  predictor. They previously fitted the same model and returned identical
  results. The column comes from `training.ols_predictor`, or is inferred from
  the target name (`sensor_pm25_raw` for the sample data), and can be chosen on
  the Modelling step.

### Added
- `streamlit_app.py` as the entry point (`1315e82`). `ui/app.py` remains as a
  small shim, because the hosted Streamlit Cloud app is configured with that file.
- GitHub Actions CI: the quick suite on Linux, Windows and macOS with Python
  3.10–3.13, plus the full suite (`ae54357`).
- `CONTRIBUTING.md` and a Code of Conduct (Contributor Covenant 2.1) (`8ce85f0`).

### Fixed
- The theme toggle no longer uses Streamlit's deprecated `components.html`
  (`68c2279`), and keeps Streamlit's own theme in sync on Streamlit Cloud
  (`14c4821`).
- The sidebar shows the real package version instead of a fixed "v5.0" (`68c2279`).
- README and context-file statements that no longer matched the code (`d0fbfeb`).

### Removed
- An empty notebook inside the package (`68c2279`).
- The AI-assistant context files are no longer published (`7dcd360`); they remain
  in the git history.

---

## v6.1 — Leakage hardening and open-source readiness *(2026-12-06)*

Commits from `7a64196` onward.

### Fixed — leakage
- **Negative lag steps** are rejected, both in config validation and inside
  `create_lag_features`.
- **Nearest-merge alignment** requires a positive `nearest_tolerance`.
- **Full-dataset cross-correlation lag detection** runs only when
  `training.evaluation_mode: retrospective` is set.
- **Outliers** are flagged rather than dropped up front, and are clipped per fold by
  `FoldOutlierClipper` (`modules/model_preprocessing.py`).
- **The default imputation** changed from linear interpolation to forward-fill.

### Added
- `modules/apply_calibration.py`, with a UI step to apply a trained model to new
  sensor data.
- `xlrd`, so that legacy `.xls` uploads work.
- The BSD-3-Clause `LICENSE`.
- The AI-assistant context files (`AGENTS.md`, `LLM_CONTEXT.md`).

### Changed
- The supervisor review record moved to `docs/review/2026-07-supervisor-review/`.
- Local Claude Code settings are no longer tracked.
- The CaliSenseAQ name is used in every document.

---

## v6.0 — Scientific correctness and test suite *(2026-09-06)*

Commits `d6f283e` … `b710860`. Most of the work was done on the
`fix/calibration-correctness` branch and merged in `0e345f2`. Each commit message
records the measured impact of its defect.

### Fixed
- **Scaling** now happens inside the model `Pipeline`, so the exported `model.pkl`
  applies to raw readings (`7c2ea4d`).
- **Hyperparameter search** is nested inside each validation fold (`e14f40c`).
- **Leaking predictors are excluded by default.** This covers reference-instrument
  channels (`d5e8dca`) and derived columns that encode the target or a reference
  channel (`a3cabd1`, `eadd8a5`).
- **Repeated timestamps** are resolved explicitly; rows are no longer dropped
  silently (`50585c6`).
- **Workflow crashes** in feature selection, resampling with text columns, and
  diagnostics (`d6f283e`).
- **MAPE** excludes reference values below 1 µg/m³. **Outlier removal** is reported
  per column. **Uploaded configs are validated** (`41142df`, `3268e84`).
- **Smaller fixes:**
  - the time-feature scaling preview (`ea3ead2`);
  - the icon font (`34bfef6`);
  - upload rewind (`bf3603b`).

### Added
- **A pytest suite** of 142 tests that replaces the smoke script, with `slow` and
  `realdata` markers (`5a27599`).
- **A warning** when never-repeating time features are validated by K-Fold
  (`fe508f4`).
- **Excel upload** (`bf3603b`).
- **Chart controls:** legend position (`bf309f3`) and axis units on every chart
  (`b710860`).

### Removed
- Drift analysis (`0da1ece`).
- The Bland-Altman plot (`f515714`).

### Changed
- `ui/theme.py` and `ui/model_guide.py` were extracted from `ui/app.py` (`8d58a81`).
- Chart and table downloads are generated only when clicked (`38b503d`).
- `streamlit` is pinned to 1.56 (`8b62a88`).

---

## v5.2 — Supervisor review, branding and real data *(2026-08-09)*

Commit `8224409`. This round implements the supervisor review of 2026-07-27; see
`docs/review/2026-07-supervisor-review/`.

- **Branding.** The product was renamed **CaliSenseAQ**.
- **Basic and Advanced modes** (`ui/workflow.py`). Diagnostics, Residual Analysis and
  README appear in Advanced mode only.
- **A reusable demo workflow** (`ui/demo_workflow.py`).
- **Expanded exports:** a researcher PDF report and Zenodo-style metadata.
- **Real data.** Scripts build the 2025 co-location dataset (`scripts/`).
- **A smoke-test script** (`tests/smoke_test.py`).

---

## v5.1 — Theme toggle *(2026-07-11)*

Commits `1fd8b1a` and `105173c`: a light/dark theme toggle, and a local launch
configuration.

---

## v5.0 — Research-Oriented Calibration Workbench *(2026-06-19 → 2026-07-02; published 2026-07-02 in `eb22061`)*

**Theme**: Major pipeline restructuring — 13-step research-grade workbench with OLS regression (statsmodels), dedicated normalization/diagnostics steps, chart-level downloads, PDF reports, and full reproducibility via `project_run.json`.

### New Features

| # | Feature | Files |
|---|---------|-------|
| 1 | **13-step pipeline** — expanded from 9 steps with dedicated Variable Selection, Feature Engineering, Normalization, and Statistical Diagnostics steps | `ui/app.py` |
| 2 | **OLS Regression via statsmodels** — full p-values, standard errors, t-statistics, coefficient table; `StatsmodelsOLSRegressor` sklearn-like wrapper | `models/train.py`, `models/model_registry.py` |
| 3 | **3 validation methods** — TimeSeriesSplit (default), K-Fold, Holdout — researcher controls strategy | `models/train.py`, `ui/app.py` |
| 4 | **Normalization step** — StandardScaler, MinMaxScaler, RobustScaler with before/after summary table | `modules/normalization.py` (NEW), `ui/app.py` |
| 5 | **Statistical Diagnostics step** — VIF table, OLS coefficient table, Shapiro-Wilk normality test in 3 tabs | `modules/diagnostics.py` (NEW), `ui/app.py` |
| 6 | **Download buttons on every chart and table** — PNG + source CSV for charts, CSV for tables | `modules/download_helpers.py` (NEW), `ui/app.py` |
| 7 | **QQ Plot** in Residual Analysis — residuals vs normal distribution with reference line | `modules/drift_analysis.py`, `ui/app.py` |
| 8 | **`project_run.json` export** — full provenance metadata for reproducibility | `modules/exporter.py`, `pipeline/run_pipeline.py` |
| 9 | **PDF Model Summary Report** — downloadable report via `fpdf2` with metrics, features, config | `modules/exporter.py` |
| 10 | **Sortable leaderboard** — sort-by dropdown + ascending toggle with smart defaults | `ui/app.py` |
| 11 | **Model groups** — Statistical Models (OLS, MLR, Ridge, Lasso) and ML Models (RF, XGBoost) organized in UI | `models/model_registry.py`, `ui/app.py` |
| 12 | **Modelling objective toggle** — Interpretability vs Prediction Accuracy (metadata-only, saved in exports) | `ui/app.py`, `modules/exporter.py` |
| 13 | **3 new imputation strategies** — `none`, `drop`, `interpolate_bfill` added to preprocessing | `modules/preprocessing.py` |
| 14 | **README as read-only** — editor removed, download-only | `ui/app.py` |

### New Files
- `modules/download_helpers.py` — chart/table download buttons
- `modules/normalization.py` — dataset normalization with sklearn scalers
- `modules/diagnostics.py` — VIF, coefficient table, Shapiro-Wilk

### v5.0.1 — Code Review & Optimization *(2026-07-02)*
- **Deprecated API migration**: replaced 50+ `use_container_width=True` → `width='stretch'` across `app.py` and `download_helpers.py`
- **State reset consolidation**: `_reset_downstream()` helper replaces 5 inline loops
- **Dead code removal**: unused `generate_time_series_cv_predictions()` removed from `train.py`
- **Import cleanup**: removed unused `Tuple` from typing imports
- **Zero deprecation warnings** in console after migration

### Breaking Changes
- `STEPS` array expanded from 9 → 13 items (dispatch table updated)
- `TrainingResult` dataclass gains 7 new fields
- `build_export_bundle()` returns expanded dict with `project_run_json` and `model_summary_pdf`
- `use_container_width` parameter removed (now `width='stretch'`)

### Dependencies Added
- `statsmodels` — OLS regression, VIF computation
- `kaleido` — Plotly PNG export
- `fpdf2` — PDF report generation

---

## v4.0 — UX & Transparency Release *(completed locally 2026-06-13; published 2026-06-19 in `fb9a1e9`, README `2e56262`)*

**Theme**: Scientific transparency, user guidance, and usability — inline help at every widget, full model explanations with formulas, expanded preprocessing options, smarter lag warnings, multi-model comparison, and several UI bug fixes.

### New Features

| # | Feature | Files |
|---|---------|-------|
| 1 | **Inline tooltips & captions on all widgets** across Steps 1–5 — every input has a `help=` popup explaining purpose, valid values, and air-quality-specific guidance | `ui/app.py` |
| 2 | **📚 Model Reference Guide expander** (Step 5) — one tab per model showing algorithm description, LaTeX formula, what inputs it needs, and a full hyperparameter table distinguishing UI-exposed (✅) from hidden/auto-tuned (❌) params | `ui/app.py` |
| 3 | **Multi-model comparison** (Step 5, post-training) — multiselect N models; 3 tabs: scatter grid (2-per-row), time-series overlay of all models, metrics table with best-value highlighting + bar chart | `ui/app.py` |
| 4 | **Expanded missing-value strategies** — added `bfill` (backward-fill) and `interpolate` (interpolation only) alongside existing `ffill` and `interpolate_ffill`; all 4 exposed in the preprocessing UI | `modules/preprocessing.py`, `ui/app.py` |
| 5 | **Lag features UX fix** — expanded caption explaining "N steps ago" concept with hourly examples, dataset-size warning (fires when `max_lag × 20 > n_rows`), per-strategy tooltips | `ui/app.py` Step 5 |
| 6 | **Upload page tooltip coverage** — file uploader, config fields (timestamp col, target col, timezone), sample data checkbox all annotated with format guidance | `ui/app.py` Step 1 |

### Bug Fixes

| # | Bug | Fix |
|---|-----|-----|
| 1 | `KeyError: 'model'` in comparison metrics bar chart | Corrected column name to `'model_name'` (matches `comparator.py`) |
| 2 | Modelling "Next ➡️" button looped back to same page | Button was indented inside `if out is not None:` block; moved to function body level with `disabled=True` guard |
| 3 | Upload page icon text overlap | CSS: zeroed font-size of Material Icons fallback `<span>`, replaced with `⬆` via `::before` |

### Smoke Test (2026-06-13)
All **11 pipeline checks passed** (0 failures):
- All 4 imputation strategies produce zero NaNs
- Stages 1–5 (Load → Preprocess → Align → EDA → Model) complete without error
- Leaderboard `model_name` column present and filterable
- Training on 165-row merged dataset: best model = lasso

---

## v3.0 — Research-Grade Extended Pipeline *(completed locally 2026-05-15; published 2026-06-19 in `fb9a1e9`)*

> The Bland-Altman plot (item 9) was removed on 2026-09-06 (`f515714`).

**Theme**: Power-user features — polynomial feature expansion, hyperparameter tuning, multi-model visual comparisons, Bland-Altman, editable README.

### New Features
| # | Feature | Files |
|---|---------|-------|
| 1 | Reference-data preprocessing toggle (outlier opt-in) | `preprocessing.py`, `run_pipeline.py`, `app.py` Step 2 |
| 2 | Polynomial features (degree 2/3) on user-chosen column subset | `feature_engineering.py`, `app.py` Step 5 |
| 3 | Pairwise interaction terms (col_i × col_j) | `feature_engineering.py`, `app.py` Step 5 |
| 4 | Variable selection — preview engineered features, multiselect subset | `train.py`, `app.py` Step 5 |
| 5 | Hyperparameter auto-tuning (RandomizedSearchCV + TimeSeriesSplit) per model | `train.py`, `app.py` Step 5 |
| 6 | Extended time/date features: unix, julian, calendar date, cyclical sin/cos, season, day name, is_weekend | `feature_engineering.py`, `app.py` Step 5 |
| 7 | Enhanced scatter: 1:1 ideal line + OLS regression fit + Pearson r annotation | `plots.py` (NEW), `app.py` Steps 6 & 7 |
| 8 | Multi-model comparison: scatter grid, time-series overlay, metrics bar chart | `plots.py`, `app.py` Step 6 |
| 9 | Bland-Altman agreement plot (optional toggle) | `plots.py`, `app.py` Step 7 |
| 10 | In-app editable README/notes tab (Markdown + live preview + download) | `app.py` Step 9 |

### New File
- `modules/plots.py` — centralised plotting utilities

### Breaking Changes
- `cached_modeling()` now takes `feature_subset_json` as third argument
- `run_modeling_stage()` now accepts `feature_subset` parameter
- `train_models()` now accepts `feature_subset` and `config['training']['tuning']`
- `TrainingResult` dataclass gains `best_params` field
- `create_time_features()` now accepts a `config` dict for flags

---

## v2.0 — Research-Grade 8-Step Pipeline *(started 2026-04-20; published in full 2026-06-19 in `fb9a1e9`)*

**Theme**: Full ML pipeline transformation — scientifically rigorous, reproducible, premium UI.

> **Provenance.** The first push, on 2026-04-20 (`77613d3`), contained only the
> foundation of v2.0:
>
> - the modular `modules/`, `models/`, `evaluation/` and `pipeline/` packages;
> - `config/default.yaml`;
> - cross-correlation lag detection;
> - a model registry;
> - a single-page Streamlit UI.
>
> The multi-step workflow, EDA, drift analysis and `TimeSeriesSplit` described
> below were first published on 2026-06-19. Drift analysis was later removed, on
> 2026-09-06 (`0da1ece`).

### New Features
- **8-step Streamlit workflow** (Upload → Preprocessing → Alignment → EDA → Modelling → Results → Post-Analysis → Export)
- **Premium dark UI**: custom CSS, Inter font, glassmorphism metric cards, gradient header, step progress bar
- **5 ML models**: Linear Regression, Ridge, Lasso, Random Forest, XGBoost (optional)
- **8 calibration metrics**: RMSE, MAE, R², MAPE, Bias, Pearson r, OLS Slope, OLS Intercept
- **Time-aware ML**: chronological train/test split + `TimeSeriesSplit` cross-validation (no data leakage)
- **Cross-correlation lag detection**: automatic optimal lag estimation between sensor and reference
- **EDA module**: distributions, correlation heatmap, missing-value heatmap, time-series, anomaly detection
- **Feature engineering**: lag features, rolling mean/std, basic time features (hour, DOW, DOM)
- **Model explainability**: feature importance (tree models), coefficients (linear models)
- **Drift analysis**: rolling RMSE/MAE/Bias, dynamic threshold drift detection
- **Post-calibration analysis**: Predicted vs Actual, residual plot, time-series overlay, rolling error, residual histogram
- **Zenodo-ready export**: calibrated CSV, model .pkl, metrics JSON, config YAML/JSON, metadata JSON
- **Full config control**: `config/default.yaml` + UI overrides at every step
- **Bundled sample data**: 7-day reference + LCS datasets (168 rows each)

### Architecture
```
modules/
  data_loader.py       — CSV load, timestamp parse, timezone normalization
  preprocessing.py     — IQR/z-score outlier removal, interpolate/ffill imputation
  alignment.py         — Resample, lag detect, inner/nearest merge
  eda.py               — EDA figures and anomaly detection
  feature_engineering.py — Lag, rolling, time features
  drift_analysis.py    — Rolling error, drift detection, post-analysis figures
  exporter.py          — CSV/JSON/YAML/pickle serialization
models/
  model_registry.py    — Supported regressors with param overrides
  train.py             — Time-aware split, TimeSeriesSplit CV, feature importance
  predict.py           — Prediction helpers
evaluation/
  metrics.py           — Full calibration metric suite
  comparator.py        — Ranked leaderboard
pipeline/
  run_pipeline.py      — 7-stage orchestrator
ui/
  app.py               — Premium 8-step Streamlit UI
```

---

## v1.0 — Multi-Model Basic Pipeline *(April 2026, before the repository existed; no git record)*

**Theme**: Added multiple model support and structured pipeline stages over v0.

### Features Added over v0
- Multiple scikit-learn models (Linear Regression, Ridge, Lasso)
- Basic train/test split with evaluation
- RMSE, MAE, R² metrics
- CSV upload + download
- Simple time alignment (resample)
- Basic missing value handling
- Minimal Streamlit UI with tabs

---

## v0.0 — Original Prototype *(April 2026, before the repository existed; no git record)*

**Theme**: Proof-of-concept single-model calibration app.

### Features
- Upload one reference CSV and one sensor CSV
- Simple Linear Regression calibration
- Basic RMSE metric
- Download calibrated CSV
- Minimal Streamlit interface

---

*Each version's detailed implementation plan is documented in `docs/versions/`.*
