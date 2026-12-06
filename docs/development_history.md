# CaliSenseAQ — Development History and Architecture Evolution

This document records how CaliSenseAQ was developed. It covers:

- when each piece of work happened and why;
- how the architecture changed along the way;
- how the product grew from a single-script prototype into a research calibration
  workbench.

It is written for reviewers who want to audit the project's history, so every claim
is tied to evidence they can check.

## Sources and conventions

- **Git history.** Commit hashes and dates come from `git log` on `main`. That
  history is identical to the GitHub repository, which has no force pushes.
- **Push log.** The dates on which work was published come from GitHub's push log:
  `GET /repos/srikrishna719/calibration_lcs/activity`.
- **Intent and design decisions** come from three places:
  - the version plans in [`docs/versions/`](versions/);
  - [`CHANGELOG.md`](../CHANGELOG.md);
  - the supervisor review record in
    [`docs/review/2026-07-supervisor-review/`](review/2026-07-supervisor-review/).
- **Development started in April 2026.** The repository was created on 2026-04-20.
  Versions v0.0 and v1.0 predate the repository, and only their plans describe them.
- **Code that was written but not yet published has no git record.** Between pushes,
  work was developed and tested locally. When this document dates a capability, the
  date is the day the code reached the public repository, not the day its plan
  says it was designed. Where the two differ, the table in
  [Reconciling the documents with git](#reconciling-the-documents-with-git) shows both.
- **History has not been rewritten.** No commits have been amended, rebased or
  backdated. Any version tags added later will be annotated as retroactive.

---

## 1. Timeline at a glance

| Date pushed | Commits | Version label | Phase |
|---|---|---|---|
| before 2026-04-20 | — (local) | v0.0, v1.0 | A. Prototype |
| 2026-04-20 | `938e16d` … `77613d3` (5) | v2.0 baseline | B. Modular core |
| 2026-06-19 | `fb9a1e9`, `2e56262` | v2.0 – v4.0 | C. Guided research workflow |
| 2026-07-02 | `eb22061` | v5.0, v5.0.1 | D. Statistical & reproducibility workbench |
| 2026-07-11 | `1fd8b1a`, `105173c` | v5.1 | D. (theme follow-up) |
| 2026-08-09 | `8224409` | v5.2 | E. Review-driven usability & real data |
| 2026-09-06 | `d6f283e` … `b710860` (24) | v6.0 | F. Scientific correctness & testing |
| 2026-12-06 | `7a64196` onward | v6.1 | G. Leakage hardening & open-source readiness |

Versions v5.1 to v6.1 were numbered on 2026-12-06, after the work was published.
The version plans and the changelog had stopped at v5.0.1.

```mermaid
flowchart LR
    A["A · Prototype<br/>pre-2026-04-20<br/>v0.0 → v1.0"]
    B["B · Modular core<br/>2026-04-20<br/>first public code"]
    C["C · Guided research workflow<br/>2026-06-19<br/>v2.0 → v4.0"]
    D["D · Statistical workbench<br/>2026-07-02 / 07-11<br/>v5.0 → v5.1"]
    E["E · Review-driven usability<br/>2026-08-09<br/>v5.2"]
    F["F · Scientific correctness<br/>2026-09-06<br/>v6.0"]
    G["G · Leakage hardening &<br/>open-source readiness<br/>2026-12-06 · v6.1"]
    A --> B --> C --> D --> E --> F --> G
```

### Size of the codebase at each milestone

These figures were measured with `git ls-tree` / `git show` on each milestone commit.
The line counts cover every tracked `.py` file.

| Milestone | Commit | Python lines | Workflow steps in UI | Automated tests |
|---|---|---|---|---|
| 2026-04-20 | `77613d3` | ~1,500 (17 files) | 1 (single page) | none |
| 2026-06-19 | `fb9a1e9` | ~4,960 | 9 | none |
| 2026-07-02 | `eb22061` | ~6,610 | 13 | none |
| 2026-08-09 | `8224409` | ~8,930 | 13 (Basic / Advanced modes) | smoke script |
| 2026-09-06 | `b710860` | ~12,860 | 13 | pytest, 16 files |
| 2026-12-06 | `01b0331` | ~15,170 | 13 + Apply Calibration | pytest, 18 files, 460 tests |

---

## 2. Development phases and strategies

### Phase A — Prototype (before 2026-04-20; v0.0 → v1.0)

**Goal.** Show that a low-cost PM2.5 sensor can be corrected against a co-located
reference instrument with standard regression.

**What existed.** v0.0 was a single `app.py` Streamlit script. It uploaded one
reference CSV and one sensor CSV, merged them on timestamp, fitted a Linear
Regression, reported RMSE and downloaded the calibrated CSV.

v1.0 split it into `preprocessing.py`, `models.py` and `metrics.py`. It also added
Ridge and Lasso, forward-fill imputation, fixed-frequency resampling, and RMSE, MAE
and R².

**Strategy.** Get a working prototype first, then find the boundaries between
stages before building further.

**Evidence.** [`docs/versions/v0_plan.md`](versions/v0_plan.md) and
[`v1_plan.md`](versions/v1_plan.md). These are not in git because the repository
did not exist yet.

### Phase B — Modular core (pushed 2026-04-20)

**Goal.** Restructure the prototype into a reusable, configuration-driven calibration
core before adding more UI.

**What was published** (`77613d3`):

- **Layered packages:**
  - `modules/` for loading, preprocessing, alignment and feature engineering;
  - `models/` for the registry, training and prediction;
  - `evaluation/` for metrics and the leaderboard;
  - `pipeline/run_pipeline.py` as the stage orchestrator;
  - `config/default.yaml`.
- **A single-page Streamlit front end** (`ui/app.py`, about 220 lines) on top of
  that core.
- **Cross-correlation lag detection** between the sensor and reference series.
- **A model registry of 8 scikit-learn regressors**, plus XGBoost when it is
  installed. The 8 are linear, multilinear, ridge, lasso, elastic net, random forest,
  gradient boosting and extra trees.

**Strategy.** Business logic goes in importable modules, and the UI only orchestrates
them. Every stage takes the configuration dict, so one config reproduces one run. This
separation is the decision everything after it builds on.

### Phase C — Guided research workflow (developed 2026-04 → 06; pushed 2026-06-19; v2.0 → v4.0)

**Goal.** Turn the single page into a guided, step-by-step research workflow and add
the analysis a calibration study needs.

**What was published** (`fb9a1e9`: 29 files changed, +5,819 / −812 lines):

- **A 9-step wizard:** Upload, Preprocessing, Alignment, EDA, Modelling, Results,
  Post-Analysis, Export and README.
- **Time-aware validation:** a chronological train/test split and `TimeSeriesSplit`
  cross-validation.
- **New modules:**
  - `eda.py`: distributions, correlation, missing values and anomalies;
  - `exporter.py`: CSV, `.pkl`, metrics JSON, config, and provenance metadata;
  - `plots.py`: scatter with a 1:1 line and OLS fit, and multi-model comparison;
  - `drift_analysis.py`: rolling error and drift detection.
- **Feature engineering:** lag, rolling and time features, polynomial expansion,
  interaction terms, and per-model `RandomizedSearchCV` tuning.
- **Usability:** inline tooltips on every widget, a Model Reference Guide with
  formulas and hyperparameter tables, a Bland-Altman plot, and an editable README tab.

**Strategy.** Development was planned in versions. Each one was designed in a plan
document, built, and checked with a smoke test before the next began:

- v2.0 restructured the workflow;
- v3.0 added power-user features;
- v4.0 added transparency and guidance.

All three were developed locally and published together on 2026-06-19. `2e56262`
updated the README to v4.0 the same day.

### Phase D — Statistical and reproducibility workbench (pushed 2026-07-02 and 07-11; v5.0, v5.1)

**Goal.** Make the tool suitable for statistical reporting as well as prediction.

**What was published** (`eb22061`):

- **The 13-step workflow**, with Variable Selection, Feature Engineering,
  Normalization and Statistical Diagnostics as their own steps.
- **OLS through statsmodels** (`StatsmodelsOLSRegressor`), with p-values, standard
  errors and t-statistics.
- **Three validation methods:** TimeSeriesSplit, K-Fold and Holdout.
- **New modules:**
  - `normalization.py`;
  - `diagnostics.py`: VIF, Shapiro-Wilk and the coefficient table;
  - `download_helpers.py`: PNG and CSV downloads for every chart and table.
- **Reporting:** a PDF model report (`fpdf2`) and a `project_run.json` reproducibility
  record.
- **Model groups:** Statistical vs ML.

v5.0.1, in the same commit, migrated deprecated Streamlit APIs and consolidated
state-reset logic.

On 2026-07-11, `1fd8b1a` and `105173c` added a light/dark theme toggle and a local
launch configuration.

**Strategy.** Treat the user as a researcher who has to report a model, not only use
it. Interpretability (coefficients, significance, diagnostics) and provenance were
put on the same footing as accuracy.

### Phase E — Review-driven usability and real data (pushed 2026-08-09; v5.2)

**Trigger.** On 2026-07-27 the supervisor reviewed the app and returned handwritten
comments. The transcription, the decisions taken and the implementation checklist are
in [`docs/review/2026-07-supervisor-review/`](review/2026-07-supervisor-review/).

**What was published** (`8224409`: 26 files changed, +2,873 / −365 lines):

- **Branding.** The product name changed from "Air Quality Sensor Calibration Lab"
  to **CaliSenseAQ**.
- **Basic and Advanced modes.** `ui/workflow.py` adds them. Diagnostics, Residual
  Analysis and README appear in Advanced mode only.
- **A reusable demo workflow** (`ui/demo_workflow.py`).
- **Richer exports** (`exporter.py`, +337 lines): a researcher PDF report and
  Zenodo-style metadata.
- **The first real dataset.** Scripts in `scripts/` build the 2025 co-location
  dataset. The data itself is not in the repository; `data/` is gitignored.
- **A smoke-test script** (`tests/smoke_test.py`).

**Strategy.** Feedback came from a domain expert, and every comment was traced to a
decision and a checklist item. The app was also tested on real co-location data for
the first time, not only the synthetic sample.

### Phase F — Scientific correctness and testing (pushed 2026-09-06; v6.0)

**Trigger.** Running on the real 2025 data exposed failures the tidy sample data had
hidden. A systematic correctness review followed. It was done on the branch
`fix/calibration-correctness` and merged in `0e345f2`.

**Defects found and fixed.** Each fix is its own commit, and each commit message
records the measured consequence.

| Commit | Defect | Consequence before the fix |
|---|---|---|
| `7c2ea4d` | The scaler was fitted on the whole dataset, then discarded | The exported `model.pkl` was wrong on raw input by up to 1,201 µg/m³, against a reference range of 11.5–59.1 |
| `e14f40c` | Hyperparameters were tuned once on data that later served as validation folds | Reported metrics were optimistically biased |
| `a3cabd1` | Derived columns such as `pm25_sensor_minus_reference` encoded the target | R² > 0.999 with nothing transferable learned |
| `d5e8dca`, `eadd8a5` | Reference-instrument channels were offered as predictors by default | The model could not be deployed on a standalone sensor |
| `50585c6` | Duplicate timestamps were dropped silently | Only 2,126 of 10,073 rows were kept, interleaved across 6 devices |
| `d6f283e` | Feature-subset, resampling and diagnostics bugs | Crashes in documented workflows |
| `41142df` | MAPE was dominated by near-zero reference values | Up to 33,000 % on a four-point series |
| `3268e84` | An uploaded config was used without validation | A bare `KeyError: 'data'` |
| `fe508f4` | Never-repeating time features were validated with K-Fold | Inflated K-Fold R²; the commit gives a measured comparison |

**Engineering changes:**

- **A pytest suite.** `5a27599` replaced the smoke script with 142 tests, organised
  by the defect each one guards. `realdata` and `slow` markers were added.
- **Scaling moved inside the model.** It now runs inside a scikit-learn `Pipeline`,
  so it is fitted per fold and is part of the exported model.
- **Nested tuning.** Hyperparameters are searched inside each validation fold.
- **Config validation** (`config/validation.py`). Missing sections are filled from
  the defaults, and unusable values are rejected by name.
- **UI refactor.** The theme and the model guide moved out of a 3,385-line
  `ui/app.py` (`8d58a81`).
- **Removed.** Drift analysis (`0da1ece`, not wanted) and Bland-Altman
  (`f515714`, which duplicated the residual-vs-fitted plot).
- **Download performance.** Chart and table downloads are generated only on click,
  which saves about 14 s per interaction (`38b503d`).
- **Excel upload, legend placement and axis units** on every chart
  (`bf3603b`, `bf309f3`, `b710860`).

**Strategy.** Correctness over features. Each defect was reproduced, measured, fixed
in its own commit and guarded by a test. A feature that could not be made
trustworthy, such as drift analysis, was removed rather than kept.

### Phase G — Leakage hardening and open-source readiness (pushed 2026-12-06; v6.1)

**What was published:**

- **`7a64196` closes the remaining leakage paths:**
  - negative lag steps are rejected;
  - nearest-merge needs a positive tolerance;
  - full-dataset lag detection runs only under an explicit `evaluation_mode:
    retrospective`;
  - outliers are flagged rather than dropped up front, and are clipped per fold
    (`FoldOutlierClipper`, `modules/model_preprocessing.py`);
  - the default imputation changed to forward-fill.

  The same commit adds `modules/apply_calibration.py`, with a UI step to apply a
  trained model to new sensor data.
- **Open-source readiness:**
  - the xlrd dependency, so `.xls` uploads work (`23c124a`);
  - the BSD-3-Clause license (`c6ed943`);
  - local settings removed from tracking (`fc52ec0`);
  - the review record moved into `docs/` (`08d6847`);
  - the AI-assistant context files committed (`a1822a2`);
  - one product name across all documents (`01b0331`).

**Strategy.** Prepare the software for independent review: an OSI license, a
reproducible local install, honest documentation of its history, and no evaluation
path that can see validation data.

---

## 3. Architecture evolution

PNG copies of every diagram in this document are in [`diagrams/`](diagrams/), for
use where Mermaid does not render, such as the JOSS paper.

The diagrams in this document are the source. Edit a diagram here, then regenerate
the images:

```bash
python scripts/render_diagrams.py
```

### 3.1 Prototype (v0.0 / v1.0, before the repository)

```mermaid
flowchart LR
    subgraph v0["v0.0 — single script"]
        U0["app.py<br/>upload · merge · LinearRegression · RMSE · download"]
    end
    subgraph v1["v1.0 — first split"]
        U1["app.py (Streamlit tabs)"] --> P1["preprocessing.py<br/>ffill · basic outliers"]
        U1 --> M1["models.py<br/>LR · Ridge · Lasso"]
        U1 --> E1["metrics.py<br/>RMSE · MAE · R²"]
    end
    v0 --> v1
```

### 3.2 Modular core (2026-04-20)

```mermaid
flowchart TB
    UI["ui/app.py<br/>single page"] --> PL["pipeline/run_pipeline.py<br/>stage orchestrator"]
    CFG[("config/default.yaml")] --> PL
    PL --> L["modules/data_loader"]
    PL --> PR["modules/preprocessing"]
    PL --> AL["modules/alignment<br/>resample · cross-correlation lag"]
    PL --> FE["modules/feature_engineering"]
    PL --> TR["models/train<br/>+ model_registry (8 + XGBoost)"]
    TR --> EV["evaluation/metrics · comparator"]
```

### 3.3 Guided workbench (2026-06-19 → 2026-08-09)

```mermaid
flowchart TB
    subgraph UI["Streamlit UI — 9 steps (06-19) → 13 steps (07-02) · Basic/Advanced modes (08-09)"]
        S["Upload → Preprocessing → Alignment → EDA → Variable Selection →<br/>Feature Engineering → Normalization → Modelling → Results →<br/>Diagnostics → Residuals → Export → README"]
    end
    UI --> PL["pipeline/run_pipeline.py"]
    CFG[("config/default.yaml")] --> PL
    PL --> CORE
    subgraph CORE["Core modules"]
        direction LR
        D1["data_loader · preprocessing · alignment"]
        D2["eda · feature_engineering"]
        D3["normalization<br/>(whole dataset, before training)"]
        D4["models/train<br/>TimeSeriesSplit · K-Fold · Holdout<br/>RandomizedSearchCV · statsmodels OLS"]
        D5["evaluation · diagnostics · plots"]
        D6["exporter<br/>CSV · pkl · JSON · YAML · PDF · project_run.json"]
    end
```

At this stage normalization and hyperparameter search ran **outside** the validation
folds. Phase F found this and fixed it.

### 3.4 Current architecture — leakage-safe core (2026-09-06 → 2026-12-06)

```mermaid
flowchart TB
    subgraph UI["Streamlit UI (ui/app.py · ui/workflow.py · ui/theme.py · ui/model_guide.py)"]
        S["13-step workflow + Apply Calibration"]
    end
    CFG[("config/default.yaml")] --> VAL["config/validation.py<br/>fill defaults · reject bad values"]
    VAL --> PL["pipeline/run_pipeline.py"]
    UI --> PL
    PL --> LD["data_loader<br/>CSV · Excel · explicit duplicate-timestamp policy"]
    LD --> PP["preprocessing<br/>flag outliers (no global drop) · ffill"]
    PP --> AL["alignment<br/>non-negative lag · bounded nearest merge"]
    AL --> LK["variable selection + leakage screen<br/>reference channels · target- and reference-encoding columns"]
    LK --> FE["feature_engineering"]
    FE --> CV
    subgraph CV["Per validation fold (TimeSeriesSplit · K-Fold · Holdout)"]
        direction LR
        CL["FoldOutlierClipper"] --> SC["Scaler"] --> MD["Model"]
        TU["nested RandomizedSearchCV"] -.-> MD
    end
    CV --> EV["evaluation<br/>metrics (MAPE floor) · leaderboard · diagnostics"]
    EV --> EX["exporter<br/>model.pkl = full sklearn Pipeline · provenance"]
    EX --> AP["apply_calibration<br/>new sensor data"]
```

Everything inside the "per validation fold" box is fitted on that fold's training
rows only, and is exported as one scikit-learn `Pipeline`. A downloaded `model.pkl`
therefore applies to raw sensor readings unchanged.

---

## 4. How the product evolved

| Aspect | Prototype (A) | Workbench (C–D) | Current (F–G) |
|---|---|---|---|
| Who it serves | the author, one dataset | a researcher stepping through a study | a researcher who must defend the result to reviewers |
| Interface | one page | guided 9 → 13 step wizard | wizard with Basic/Advanced modes, plus applying a model to new data |
| Validation | train/test split | chronological split, TimeSeriesSplit, K-Fold, Holdout | the same methods, with every fitted transform kept inside the fold |
| Models | Linear Regression | linear, regularised, tree ensembles, XGBoost, statsmodels OLS | same set, with tuning nested per fold |
| Trust safeguards | none | tooltips, model guide | leakage screens, deployability filter, explicit duplicate handling, honest MAPE, config validation |
| Outputs | calibrated CSV | CSV, model, metrics, config, PDF, provenance | the same, and the exported model is self-contained |
| Quality assurance | manual | smoke checks | 460 pytest tests, including real-data tests |

The product moved through three identities:

- a **calibration script**;
- a **guided calibration workbench** that makes every modelling choice visible;
- **scientific software whose numbers can be trusted.** In this stage effort went
  less into new features and more into making sure the reported metrics mean what
  they appear to mean.

---

## 5. Reconciling the documents with git

The version plans and the changelog were written as the work was planned. In several
places git shows publication dates that differ from them.

| Document claim | Git evidence | Interpretation |
|---|---|---|
| v2.0 dated 2026-04-20, with the 8-step UI, EDA, drift and TimeSeriesSplit | The 2026-04-20 push (`77613d3`) is a single-page app with a modular core; the 8/9-step workflow, EDA, drift and TimeSeriesSplit first appear in `fb9a1e9` (2026-06-19) | v2.0 was planned from April; the code published on 04-20 is its foundation |
| v3.0 dated 2026-05-15; v4.0 dated 2026-06-13 | No commits between 2026-04-20 and 2026-06-19 | Developed locally; published together on 2026-06-19 (`fb9a1e9`, `2e56262`) |
| v5.0 dated 2026-06-19 → 2026-07-02 | `eb22061`, 2026-07-02 | Consistent |
| The changelog ended at v5.0.1 | Pushes on 07-11, 08-09, 09-06 and 12-06 | Numbered v5.1, v5.2, v6.0 and v6.1 on 2026-12-06, after publication; recorded in this document and the changelog |
| Bland-Altman (v3.0) and drift analysis (v2.0) listed as features | Both removed on 2026-09-06 (`f515714`, `0da1ece`) | Removed by design; reasons are in the commit messages |
| Two author names: "Sri Krishna" and "srikrishna719" | `938e16d`–`0916835` were made in the GitHub web editor | The same person; a `.mailmap` to unify them is planned |

---

## 6. Development practice

- **Plans before code (v2–v5).** Each version has a plan in `docs/versions/` listing
  goals, file-level changes and breaking changes.
- **External review.** Supervisor feedback was transcribed, turned into decisions,
  and tracked to implementation.
- **Defect-driven commits (from Phase F).** One defect per commit. Each message
  states the measured consequence and how the fix was verified.
- **Tests guard fixes.** Every correctness fix has a test that fails without it.
- **Tested on real data.** The `realdata` tests cover the messy properties of the
  2025 co-location export.
- **AI assistance.** Development used AI coding assistants, including Claude Code
  and Codex. Their context files (`CLAUDE.md`, `AGENTS.md`, `LLM_CONTEXT.md`) were
  committed in v6.1 and are no longer tracked from v7.0; they remain in the git
  history. The full disclosure will be in the JOSS paper.
