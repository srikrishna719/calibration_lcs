# LLM Context — CaliSenseAQ

Orientation for a language model asked to read, explain, or change this codebase.
It assumes no prior exposure to the repo or the domain. Facts here were read off
the code at the commit that introduced this file; where a statement is a
judgement rather than a fact, it says so.

If you only read one section, read **Invariants** — it lists the rules that are
easy to break without any test or type error telling you.

---

## 1. What this project is

CaliSenseAQ calibrates **low-cost air quality sensors (LCS)** against
**reference-grade instruments**.

The physical setup: a cheap sensor and an expensive regulatory-grade analyser sit
side by side at the same site, measuring the same air, for weeks or months. This
is called **co-location**. The cheap sensor drifts and responds to temperature and
humidity; the reference does not. You fit a model mapping the cheap sensor's
readings (plus its own temperature/humidity channels) onto the reference values.
That fitted model is the deliverable — it gets exported and later applied to the
cheap sensor *alone*, deployed somewhere with no reference instrument nearby.

Two consequences drive much of the design, and are the source of most of the
non-obvious code:

1. **The model must run without the reference.** Any predictor only available
   during co-location is useless in deployment, however good it looks in
   validation. See `deployable_feature_subset` and `modules/leakage.py`.
2. **The data is a time series.** Rows are hourly and ordered. Shuffling past and
   future together inflates every score. See `split_train_test_by_time` and the
   default `timeseriessplit`.

Target pollutant defaults to PM2.5 (`pm25`), typically in micrograms per cubic
metre, but the target column is configurable and nothing hard-codes the pollutant.

It is research tooling, not a production service: a researcher drives a Streamlit
wizard, inspects each stage, and exports a reproducible bundle.

---

## 2. Repository layout

Pure Python, no compiled components. Roughly 15.3k lines of tracked Python.

The code is the `calisenseaq` package in `src/calisenseaq/` (src layout); the
first seven entries below live there. Install it with `pip install -e .` — tests
import the installed package.

```
config/          default.yaml (the single source of tunable behaviour) + validation.py
modules/         stage implementations — data_loader, preprocessing, alignment, eda,
                 feature_engineering, normalization, leakage, plots, diagnostics,
                 exporter, download_helpers, units
models/          model_registry.py, train.py (the training engine), predict.py
evaluation/      metrics.py (metric suite), comparator.py (leaderboard + best model)
pipeline/        run_pipeline.py — stage functions + run_full_pipeline
ui/              app.py (~3.1k lines, the wizard) + workflow, demo_workflow, theme,
                 model_guide
tests/           pytest suite, 460 tests, conftest.py holds fixtures
sample_data/     bundled synthetic reference + sensor CSVs (168 rows, 7 days)
scripts/         one-off data-prep scripts for the 2025 co-location dataset
docs/versions/   historical plan documents (v0–v5); not current design docs
streamlit_app.py root entry point for Streamlit (runs calisenseaq/ui/app.py)
ui/app.py        root-level shim kept only for the Streamlit Cloud deployment
```

`data/` is **gitignored** and holds the real 2025 co-location files. Anything that
needs it must skip when absent.

### The two-layer rule

There are two entry points sharing one set of stage functions:

- **Non-interactive**: `pipeline/run_pipeline.py` → `run_full_pipeline()`
- **Interactive**: `ui/app.py` (Streamlit)

Both call the same functions in `modules/`, `models/`, `evaluation/`. Business
logic lives there, **never in the UI**. `ui/app.py` is presentation, state
management, and wiring only. When adding behaviour, put the computation in a
module and call it from both layers.

---

## 3. Invariants

The rules this codebase depends on. Most have a regression test, and the test
names usually say what went wrong historically.

### Data and naming

- After alignment the reference target column is prefixed: modelling uses
  `f"{reference_prefix}_{target_column}"`, e.g. `reference_pm25`. Sensor columns
  get `sensor_`. Prefixes come from `config["data"]`.
- Real files often carry their own prefixes, so doubled names like
  `reference_reference_temperature` are expected, not a bug.
- **Repeated timestamps are never resolved arbitrarily.** A file holding several
  co-located devices has many rows per timestamp; keeping one silently discards
  most of the data and interleaves devices (one real case: 10,073 rows down to
  2,126). `config["data"]["duplicate_timestamps"]` defaults to `error`; strategies
  are `error|first|last|mean|median`, with `device_column` plus
  `reference_device`/`sensor_device` to select a single series.

### Reading input

- All tabular reads go through `modules.data_loader.read_tabular`, which rewinds
  the source first. Uploaded file objects get read more than once per interaction
  and pandas leaves them at EOF, so reading directly with `pd.read_csv` produces
  "No columns to parse from file" on the second read. `load_csv` is a
  back-compatible alias for the same function.
- CSV and Excel are both supported (`.csv`, `.txt`, `.xlsx`, `.xlsm`, `.xltx`,
  `.xltm`, `.xls`). Multi-sheet workbooks get a sheet picker, and `sheet_name`
  threads through `load_and_validate_dataset`.

### Modelling correctness

- **Never shuffle the chronological split.** `split_train_test_by_time` is
  ordered. Validation methods are `timeseriessplit` (default), `kfold` and
  `holdout`, normalised by `_canonical_validation_method`.
- **Scaling lives inside the estimator.** `build_estimator` returns a sklearn
  `Pipeline([("scaler", …), ("model", …)])`, so the scaler is fit per training
  fold rather than once over all rows, and travels with the exported `.pkl`. Use
  `final_estimator()` / `fitted_scaler()` to reach inside one.
- **Tuning is nested.** When tuning is enabled a search runs *inside each outer
  fold* (`generate_validation_predictions(..., tuning=...)`), with per-fold choices
  recorded in `TrainingResult.nested_best_params`. `best_params` is the separate
  final search over all rows. Tuning once up front and then scoring folds would
  select parameters on the same data that scores them.
- **Residuals are `predicted - actual`** everywhere — metrics, plots, exports.
- **A model's fitted feature names must reach prediction.**
  `TrainingResult.feature_names` is passed to
  `predict_with_model(..., feature_names=...)` and `select_model_features`.
  Inferring features by dropping the target and timestamp breaks any model trained
  on a subset; it once produced predictions wrong by up to ~1200 against a data
  range of 11–59.
- `StatsmodelsOLSRegressor` (the statsmodels wrapper supplying p-values, standard
  errors and t-stats) **raises on missing feature columns**. It must not
  substitute zeros, which returns plausible numbers from a model that was never
  fitted — that is why the feature-subset bug above stayed hidden for the two OLS
  models.
- `ols_regression` and `multiple_linear_regression` are routed to that wrapper
  inside `train_models`; their registry entries are placeholders.

### Predictor screening

- Reference-prefixed columns are **excluded from predictors by default**
  (`training.include_reference_predictors: false`). Including them makes metrics
  look better, which is exactly why they mislead: a deployed sensor will not have
  them.
- Columns that reconstruct the target algebraically (for example a
  sensor-minus-reference difference) are found by a **pairwise least-squares scan**
  in `modules/leakage.py` and dropped
  (`training.include_target_encoding_predictors: false`). Correlation cannot find
  these — one real column had univariate R² of 0.15 while reconstructing the target
  at R² above 0.999. When naming gives no hint which column of a pair is derived,
  **both** are dropped and the report explains why.

### Time features

- `add_time_features` is off by default. `ALWAYS_MONOTONIC_TIME_FEATURES`
  (`unix_timestamp`, `calendar_date`) and `SEASONAL_TIME_FEATURES` (`julian_date`,
  `season`) never repeat within a short dataset, so a model can use them to index
  rows rather than learn physics. `monotonic_time_features()` accounts for the
  dataset span — `julian_date` repeats annually, so it is only flagged when the
  data spans under a year.
- The UI warns when such a feature is combined with shuffled K-Fold. That pairing
  makes fold scores go *up* while forward performance goes down, so a user
  comparing models on K-Fold would pick close to the worst one.

### Charts and downloads

- Download payloads are **deferred callables** passed to `st.download_button`, so
  Kaleido PNG rendering happens on click rather than on every rerun. This needs
  `streamlit>=1.56`.
- PNG export renders **server-side from the Python figure**, which never hears
  about browser-side legend clicks. Legend `itemclick`/`itemdoubleclick` are
  therefore off by default (`modules.plots.apply_legend_layout`) so the file
  matches the screen; a checkbox opts back in.
- Axis labels carry units via `modules/units.py` (`suggest_unit`, `resolve_unit`,
  `format_axis_label`). Units are *suggested* from the column name and stay
  editable — nothing in the pipeline verifies what units a file is actually in, so
  a suggestion is a convenience, never a claim.
- Chart-customization widget keys embed the chart's **subject**. Streamlit only
  honours a widget's default on first render, so a key that does not change with
  the plotted column leaves stale text behind — a temperature histogram still
  titled "Distribution of reference_pm25".

### Reproducibility

- `random_state` (default 42, from `config["app"]`) flows into the registry,
  tuning and CV splitters. Keep that plumbing intact when touching training.
- Exports embed provenance metadata.

---

## 4. Configuration

Everything is driven by one config dict loaded from `config/default.yaml`
(`load_config` accepts YAML or JSON). It is threaded through every stage; **there
is no global state**. When adding a feature, add its knobs here first.

Top-level keys: `app`, `data`, `preprocessing` (with independent `reference` and
`sensor` sub-configs), `alignment`, `feature_engineering`, `normalization`,
`training` (including `selected_models`, `model_params`, `validation_method` and
optional `tuning`), `evaluation`.

`config/validation.py` fills missing sections from packaged defaults, raises
`ConfigError` naming the offending key, migrates legacy `validation:`/`modelling:`
blocks into `training.*` **before** merging defaults, and reports likely typos via
`unknown_sections()`.

Two defaults that look wrong but are deliberate:

- `preprocessing.reference.outlier_method: none` — the reference *is* the target;
  trimming it changes what you are calibrating to.
- `preprocessing.outlier_columns: []` means screen every column, and the loss
  compounds with column count (~11% of rows across 16 independent gaussian
  columns). Name columns explicitly to screen only those.

---

## 5. Pipeline stages

Discrete functions in `pipeline/run_pipeline.py`, each taking the config dict,
runnable independently or through `run_full_pipeline`:

1. `load_input_data` → `modules/data_loader.py` — read, validate, normalise
   timestamps and timezone, resolve duplicate timestamps
2. `run_preprocessing_stage` → `modules/preprocessing.py` — missing values and
   outliers, reference and sensor configured separately
3. `run_alignment_stage` → `modules/alignment.py` — resample and merge;
   cross-correlation lag detection only when `max_lag_steps` > 0 and
   `evaluation_mode` is `retrospective`. Resampling aggregates numeric columns only and reports what it
   dropped
4. `run_eda_stage` → `modules/eda.py`
5. `run_modeling_stage` → `modules/feature_engineering.py` +
   `modules/normalization.py` + `models/train.py` + `evaluation/comparator.py`
6. `build_export_bundle` → `modules/exporter.py` — calibrated CSVs, model `.pkl`,
   metrics JSON, config YAML/JSON, metadata JSON, optional PDF report

Supporting functions worth knowing: `diagnose_empty_modelling_frame` (explains an
empty merge instead of raising a bare error), `screen_leaking_columns`,
`deployable_feature_subset`, `train_on_prepared_dataset`.

`models/train.py` returns `List[TrainingResult]` — the central dataclass carrying
model, metrics, predictions, feature importance/coefficients, OLS diagnostics,
residuals, `feature_names`, `normalization_method`, `best_params` and
`nested_best_params`.

`evaluation/comparator.py` builds the ranked leaderboard and picks the best model,
sorted per `config["evaluation"]` (default: RMSE ascending).

---

## 6. The Streamlit UI

`ui/app.py` is the only UI entry point: a **14-step wizard** defined by `STEPS` /
`STEP_KEYS` (Upload → Preprocessing → Alignment → EDA → Variable Selection →
Feature Engineering → Normalization → Modelling → Validation & Results →
Apply Calibration → Statistical Diagnostics → Residual Analysis → Export →
README), with one `render_*` function per step. Statistical Diagnostics, Residual
Analysis and README are Advanced-mode only.

Patterns to follow:

- State lives in `st.session_state`, initialised in `init_state()`. Each step
  clears downstream outputs when an upstream input changes.
- `cached_*` wrappers (`@st.cache_data`) re-key on a **serialized config string**
  (`_cfg_to_json`), because dicts are not hashable. When changing what a stage
  consumes, make sure the `cached_*` signature includes it or the cache will not
  invalidate.
- Basic vs Advanced mode hides steps, and navigation skips hidden ones
  (`ui/workflow.py`).
- `report_error(exc)` shows tracebacks only in Advanced mode.
- Extracted helpers: `ui/theme.py` (CSS), `ui/model_guide.py` (static per-model
  reference content), `ui/demo_workflow.py` (the "run everything with sample data"
  path), `ui/workflow.py` (step visibility and column-name suggestions).

**Known weak spot — judgement, not fact:** coverage of the Streamlit render path
is thin. Two regressions reached the running app despite a fully green suite: a
module split that broke the Modelling step, and the upload double-read.
`streamlit.testing.v1.AppTest` would close the gap. Until it exists, **run the app**
after UI changes — tests alone do not catch this class of bug.

---

## 7. Tests

pytest, under `tests/`, fixtures in `tests/conftest.py`, 460 tests,
`--strict-markers`.

```bash
pytest                    # full suite
pytest -m "not slow"      # skip full-pipeline / multi-model runs
pytest -m realdata        # only the 2025 co-location tests
```

Two markers matter. `slow` covers full-pipeline runs. `realdata` needs
`data/processed_2025_trends/`, which is gitignored, so those tests skip when it is
absent — they exist because the bundled sample data is synthetic and tidy, while
the real file carries text columns, all-NaN channels, duplicate timestamps across
co-located devices, and derived columns that encode the target.

Test files are named by concern, and each file's docstring states which defect it
pins. Follow that convention: a new test should say what breaking it would mean.
Most existing tests were checked for teeth by reverting the fix and confirming the
test fails.

No linter is configured. `COMMANDS.md` has the full command reference.

---

## 8. Local environment notes

Windows. Tooling here uses bash (`/` paths, `/dev/null`). Two virtualenvs exist,
and **`.venv` is the one with the test dependencies** — `.venv-1` has no pytest.

```bash
pip install -e ".[test]"        # once per venv; tests import the package
streamlit run streamlit_app.py  # primary entry point
```

There is no command-line entry point yet; call `run_full_pipeline()` from
`calisenseaq.pipeline.run_pipeline` for a non-interactive run.

Deployed at `https://calibration-lcs.streamlit.app/`, auto-deploying from GitHub
`main`. One Streamlit Cloud behaviour worth knowing: after a push that adds a new
module or symbol, the warm container can keep a stale module object and fail with
an `ImportError` on the new name while already serving the new `app.py`. Page
reloads do not clear it. A **Reboot app** from Manage app does, as does any change
to `requirements.txt`, which forces an environment rebuild.

---

## 9. Documentation drift and open questions

Treat these as unreliable until corrected:

- `README.md` describes fewer UI steps than exist and predates several features.
- `CLAUDE.md` says loading is CSV-only; Excel is supported. It also does not
  mention `modules/leakage.py`, `modules/units.py` or `config/validation.py`.
- `docs/versions/*.md` are historical plans, not current design.
- `CHANGELOG.md` is the better record of recent intent.

**Open decision, not a bug:** `docs/review/2026-07-supervisor-review/` (a senior
reviewer's notes) states in three places that time features should be appended
*after* normalization so they are not scaled. Commit `ea3ead2` reversed this, and
the deployed app runs the reversed version. This is unresolved and belongs to the
project owner — do not "fix" it in either direction without asking.
