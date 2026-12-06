# Contributing to CaliSenseAQ

Thank you for your interest in CaliSenseAQ. This page covers how to ask for help,
how to report a problem, and how to contribute changes. Everyone taking part is
expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Getting help

Open an [issue](https://github.com/srikrishna719/calibration_lcs/issues) and
describe what you are trying to do. Questions about using the app, about
interpreting the calibration metrics, or about whether CaliSenseAQ suits your sensor
data are all welcome.

## Reporting a bug

Open an [issue](https://github.com/srikrishna719/calibration_lcs/issues) and
include:

- **What you did and what happened.** Give the step in the workflow, the settings
  you chose, and the full error message or traceback if there was one.
- **What you expected** to happen instead.
- **Your versions:**
  - the CaliSenseAQ version, from
    `python -c "import calisenseaq; print(calisenseaq.__version__)"`;
  - your operating system and Python version;
  - the output of `pip list` if the problem may depend on library versions.
- **A way to reproduce it.** Ideally use the bundled sample data. Otherwise give a
  small extract of your own data showing the column names and a few rows. Don't
  post data you are not allowed to share; a description of its structure is often
  enough.

Report security problems privately instead, through the repository's **Security**
tab (**Report a vulnerability**).

## Contributing changes

### Set up a development environment

```bash
git clone https://github.com/srikrishna719/calibration_lcs.git
cd calibration_lcs
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[test,xgboost]"
```

The code is the `calisenseaq` package in `src/calisenseaq/`. Start the app with:

```bash
streamlit run streamlit_app.py
```

### Run the tests

```bash
pytest -m "not slow"     # quick: everything except the multi-model pipeline runs
pytest                   # full suite
```

Tests marked `realdata` need a co-location dataset that is not in the repository,
so they skip on most machines. GitHub Actions runs the suite on Linux, Windows and
macOS with Python 3.10–3.13 for every pull request and every push to `main`.

### Rules the code follows

- **Logic in the core.** Calibration logic lives in the core packages (`modules/`,
  `models/`, `evaluation/`, `pipeline/`), never in the Streamlit UI (`ui/`). The UI
  collects settings, calls the pipeline stages, and displays what they return.
- **Settings in the configuration.** Every tunable behaviour is a key in
  `config/default.yaml`, checked by `config/validation.py`. A new option starts
  there.
- **No information leaks from validation data.** Anything estimated from data must
  be fitted on training rows only:
  - scalers, outlier bounds and hyperparameter searches belong inside the
    per-fold scikit-learn `Pipeline` built in `models/train.py`;
  - the default validation (`TimeSeriesSplit`) and the holdout split are
    chronological, so no future rows are used to predict the past.

  A change that could let validation data influence training needs a test showing
  it doesn't.
- **Reproducibility.** `random_state` comes from `config["app"]["random_state"]`
  and is passed to every random component. Keep it that way.
- **Every fix gets a test** that fails without the fix.

### Submitting a change

1. Fork the repository and create a branch from `main`.
2. Make the change with tests, and update the README or `CHANGELOG.md` if behaviour
   that users see changes.
3. Make sure `pytest` passes.
4. Write commit messages in the style the history uses: a short prefix, then a
   summary line, then a body explaining why. The prefixes are `fix:`, `feat:`,
   `docs:`, `refactor:`, `perf:`, `test:`, `ci:`, `build:` and `chore:`.
5. Open a pull request against `main` that describes the problem and how you
   checked the change.

By contributing, you agree that your contributions are licensed under the
project's [BSD 3-Clause License](LICENSE).
