"""Statistical diagnostics for calibration models."""

from __future__ import annotations

from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

try:
    from scipy import stats as scipy_stats
except ImportError:  # pragma: no cover
    scipy_stats = None

try:
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor
except ImportError:  # pragma: no cover
    sm = None
    variance_inflation_factor = None


# Column names produced by ``compute_coefficient_table``. Anything that renders
# or reformats that table must use these exact names — the casing has silently
# broken PDF and UI formatting before.
COEFFICIENT_TABLE_COLUMNS = [
    "Variable",
    "Coefficient",
    "Std Error",
    "t-statistic",
    "p-value",
]


def compute_vif(X: pd.DataFrame) -> pd.DataFrame:
    """Compute variance inflation factor for each numeric predictor."""
    if sm is None or variance_inflation_factor is None:
        raise ImportError("statsmodels is required for VIF computation.")

    numeric_X = (
        X.select_dtypes(include=[np.number])
        .replace([np.inf, -np.inf], np.nan)
        .dropna(axis=0)
    )
    constant_columns = [
        column for column in numeric_X.columns
        if numeric_X[column].nunique(dropna=True) <= 1
    ]
    numeric_X = numeric_X.drop(columns=constant_columns, errors="ignore")
    columns = numeric_X.columns.tolist()

    if not columns:
        rows = [
            {"Variable": str(column), "VIF": float("nan"), "Status": "constant column excluded"}
            for column in constant_columns
        ]
        result = pd.DataFrame(rows, columns=["Variable", "VIF", "Status"])
        result.attrs["rows_used"] = int(len(numeric_X))
        result.attrs["constant_columns"] = [str(column) for column in constant_columns]
        return result
    if len(columns) == 1 or numeric_X.empty:
        rows = [
            {"Variable": str(column), "VIF": 1.0, "Status": "single predictor"}
            for column in columns
        ]
        rows.extend(
            {"Variable": str(column), "VIF": float("nan"), "Status": "constant column excluded"}
            for column in constant_columns
        )
        result = pd.DataFrame(rows)
        result.attrs["rows_used"] = int(len(numeric_X))
        result.attrs["constant_columns"] = [str(column) for column in constant_columns]
        return result

    X_with_const = sm.add_constant(numeric_X, has_constant="add")
    rows: list[dict[str, float | str]] = []
    for index, column in enumerate(X_with_const.columns):
        if column == "const":
            continue
        try:
            vif_value = variance_inflation_factor(X_with_const.to_numpy(dtype=float), index)
            vif = round(float(vif_value), 4)
            status = "ok" if np.isfinite(vif) else "infinite or unstable"
        except Exception:
            vif = float("nan")
            status = "could not compute"
        rows.append({"Variable": str(column), "VIF": vif, "Status": status})

    rows.extend(
        {"Variable": str(column), "VIF": float("nan"), "Status": "constant column excluded"}
        for column in constant_columns
    )
    result = pd.DataFrame(rows).sort_values("VIF", ascending=False).reset_index(drop=True)
    result.attrs["rows_used"] = int(len(numeric_X))
    result.attrs["constant_columns"] = [str(column) for column in constant_columns]
    return result


def _result_names(ols_result: Any, feature_names: Optional[Iterable[str]] = None) -> list[str]:
    """Infer coefficient names from statsmodels results or fallback feature names."""
    params = getattr(ols_result, "params", [])
    param_count = len(params)

    if hasattr(params, "index"):
        return [str(name) for name in params.index.tolist()]

    model = getattr(ols_result, "model", None)
    exog_names = getattr(model, "exog_names", None)
    if exog_names:
        return [str(name) for name in exog_names]

    names = list(feature_names or [])
    if len(names) == param_count - 1:
        names = ["const", *names]
    if len(names) != param_count:
        names = [f"x{i}" for i in range(param_count)]
    return [str(name) for name in names]


def _as_named_series(values: Any, names: list[str]) -> pd.Series:
    """Convert statsmodels arrays/Series into a named pandas Series."""
    if isinstance(values, pd.Series):
        return values
    arr = np.asarray(values, dtype=float).ravel()
    return pd.Series(arr, index=names[: len(arr)])


def compute_coefficient_table(
    ols_result: Any,
    feature_names: Optional[Iterable[str]] = None,
    X: Optional[pd.DataFrame] = None,
    y: Optional[pd.Series] = None,
) -> Optional[pd.DataFrame]:
    """Build a coefficient table from a statsmodels OLS result.

    Optional sklearn fallback arguments are kept so existing callers can pass a
    fitted sklearn linear model plus training data and still receive a table.
    """
    if all(hasattr(ols_result, attr) for attr in ("params", "bse", "tvalues", "pvalues")):
        names = _result_names(ols_result, feature_names)
        params = _as_named_series(ols_result.params, names)
        bse = _as_named_series(ols_result.bse, names)
        tvalues = _as_named_series(ols_result.tvalues, names)
        pvalues = _as_named_series(ols_result.pvalues, names)

        rows = []
        for name in params.index:
            rows.append({
                "Variable": str(name),
                "Coefficient": round(float(params.loc[name]), 6),
                "Std Error": round(float(bse.loc[name]), 6),
                "t-statistic": round(float(tvalues.loc[name]), 6),
                "p-value": round(float(pvalues.loc[name]), 6),
            })
        return pd.DataFrame(rows, columns=COEFFICIENT_TABLE_COLUMNS)

    if hasattr(ols_result, "coef_"):
        names = [str(name) for name in (feature_names or [])]
        coefs = np.asarray(ols_result.coef_, dtype=float).ravel()

        if sm is not None and X is not None and y is not None:
            try:
                model_X = X[names] if names else X
                model_X = sm.add_constant(model_X, has_constant="add")
                fitted = sm.OLS(y, model_X, missing="drop").fit()
                return compute_coefficient_table(fitted)
            except Exception:
                pass

        rows = []
        if hasattr(ols_result, "intercept_"):
            intercept = np.asarray(ols_result.intercept_, dtype=float).ravel()
            if intercept.size:
                rows.append({
                    "Variable": "const",
                    "Coefficient": round(float(intercept[0]), 6),
                    "Std Error": float("nan"),
                    "t-statistic": float("nan"),
                    "p-value": float("nan"),
                })
        rows.extend({
            "Variable": name,
            "Coefficient": round(float(coef), 6),
            "Std Error": float("nan"),
            "t-statistic": float("nan"),
            "p-value": float("nan"),
        } for name, coef in zip(names, coefs))
        return pd.DataFrame(rows) if rows else None

    return None


SHAPIRO_MAX_SAMPLE = 5000


def shapiro_wilk_test(residuals: np.ndarray | pd.Series) -> dict[str, float]:
    """Run a Shapiro-Wilk normality test on residuals.

    Above ``SHAPIRO_MAX_SAMPLE`` finite residuals a fixed random sample of that
    size is tested, because scipy's p-value is unreliable beyond it.
    ``n_total`` and ``n_used`` report the finite residuals and the number tested.
    """
    if scipy_stats is None:
        raise ImportError("scipy is required for Shapiro-Wilk normality testing.")

    residuals_arr = np.asarray(residuals, dtype=float)
    residuals_arr = residuals_arr[np.isfinite(residuals_arr)]
    n_total = int(residuals_arr.size)

    if residuals_arr.size < 3:
        return {
            "statistic": float("nan"), "p_value": float("nan"),
            "n_total": n_total, "n_used": n_total,
        }

    if residuals_arr.size > SHAPIRO_MAX_SAMPLE:
        rng = np.random.default_rng(42)
        residuals_arr = rng.choice(residuals_arr, size=SHAPIRO_MAX_SAMPLE, replace=False)

    statistic, p_value = scipy_stats.shapiro(residuals_arr)
    return {
        "statistic": round(float(statistic), 6),
        "p_value": round(float(p_value), 6),
        "n_total": n_total,
        "n_used": int(residuals_arr.size),
    }


def coefficient_table_note(validation_method: Optional[str]) -> str:
    """Explain where the coefficient table comes from and how far to trust it."""
    fitted_on = (
        "the training split only (Holdout fits the final model once and never refits it)"
        if validation_method == "holdout"
        else "all modelling rows (the final model is refit on them after validation)"
    )
    return (
        f"Estimated by the final model, fitted on {fitted_on}. The standard errors, "
        "t-statistics and p-values are the classical OLS ones, which assume independent "
        "errors. Consecutive readings in a time series usually have correlated errors, so "
        "the real uncertainty is larger and these p-values are optimistic. Treat them as "
        "a guide to which predictors matter, not as exact significance tests."
    )


def shapiro_note(shapiro_result: dict[str, Any]) -> str:
    """Explain which residuals Shapiro-Wilk tested and how to read its p-value."""
    n_total = int(shapiro_result.get("n_total", 0) or 0)
    n_used = int(shapiro_result.get("n_used", n_total) or 0)
    if n_total < 3:
        return "Too few validation residuals to run the test (it needs at least 3)."
    tested = (
        f"{n_total:,} validation residuals"
        if n_used == n_total
        else f"a fixed random sample of {n_used:,} of the {n_total:,} validation residuals"
    )
    return (
        f"Tests whether the residuals look normally distributed, using {tested}: the "
        "out-of-fold or held-out errors behind the leaderboard, not the in-sample errors "
        "of the coefficient table. A p-value below 0.05 suggests they are not normal. "
        "With hundreds of residuals or more, even small and harmless departures give a "
        "small p-value, so check the histogram and QQ plot in Residual Analysis before "
        "acting on it. Normality matters for the p-values in the coefficient table, not "
        "for the calibrated values."
    )
