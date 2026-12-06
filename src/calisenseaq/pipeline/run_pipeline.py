"""End-to-end calibration pipeline orchestration.

Splits the workflow into discrete stages that can be run independently
from the Streamlit UI or as a single end-to-end call.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from calisenseaq.config.validation import load_config as _load_validated_config
from calisenseaq.evaluation.comparator import create_leaderboard, select_best_model
from calisenseaq.models.predict import predict_with_model
from calisenseaq.models.train import default_ols_predictor, fitted_scaler, train_models
from calisenseaq.modules.alignment import align_and_merge_datasets
from calisenseaq.modules.data_loader import load_and_validate_dataset
from calisenseaq.modules.eda import generate_eda_outputs
from calisenseaq.modules.exporter import (
    export_config_json_bytes,
    export_config_yaml_bytes,
    export_dataframe_csv_bytes,
    export_all_model_metrics_json_bytes,
    export_metadata_json_bytes,
    export_metrics_json_bytes,
    export_model_bytes,
    export_research_report_pdf,
    export_model_summary_report_pdf,
    export_project_run_json_bytes,
)
from calisenseaq.modules.feature_engineering import append_time_features, engineer_sensor_features
from calisenseaq.modules.leakage import (
    LeakageReport,
    find_reference_encoding_columns,
    find_target_encoding_columns,
)
from calisenseaq.modules.normalization import get_normalization_summary, normalize_dataset
from calisenseaq.modules.preprocessing import preprocess_dataset, validate_missing_strategy_for_validation


# -----------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------

def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load pipeline configuration from YAML or JSON.

    Missing sections are filled from the packaged defaults and unusable values
    are rejected by name, so a stage never meets a half-built config.
    """
    return _load_validated_config(config_path)


# -----------------------------------------------------------------------
# Stage 1 — Data Loading
# -----------------------------------------------------------------------

def load_input_data(
    reference_source: Any,
    sensor_source: Any,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Load and validate the reference and LCS datasets."""
    data_cfg = config["data"]
    ts_col = str(data_cfg["timestamp_column"])
    tz = str(data_cfg.get("timezone", "UTC"))
    duplicate_strategy = str(data_cfg.get("duplicate_timestamps", "error"))
    device_column = data_cfg.get("device_column") or None

    reference_df, reference_duplicates = load_and_validate_dataset(
        source=reference_source,
        timestamp_column=ts_col,
        dataset_name="Reference",
        timezone=tz,
        duplicate_strategy=duplicate_strategy,
        group_column=device_column,
        group_value=data_cfg.get("reference_device") or None,
        return_summary=True,
    )
    sensor_df, sensor_duplicates = load_and_validate_dataset(
        source=sensor_source,
        timestamp_column=ts_col,
        dataset_name="LCS",
        timezone=tz,
        duplicate_strategy=duplicate_strategy,
        group_column=device_column,
        group_value=data_cfg.get("sensor_device") or None,
        return_summary=True,
    )
    return {
        "reference_raw": reference_df,
        "sensor_raw": sensor_df,
        "duplicate_summary": {
            "reference": reference_duplicates,
            "sensor": sensor_duplicates,
        },
    }


# -----------------------------------------------------------------------
# Stage 2 — Preprocessing
# -----------------------------------------------------------------------

def run_preprocessing_stage(
    reference_df: Any,
    sensor_df: Any,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Clean the Reference and LCS datasets with independent settings."""
    data_cfg = config["data"]
    ts_col = str(data_cfg["timestamp_column"])
    target_col = str(data_cfg["target_column"])

    prep_cfg = config["preprocessing"]
    sensor_prep_cfg = dict(prep_cfg.get("sensor", prep_cfg))
    ref_prep_cfg = dict(prep_cfg.get("reference", prep_cfg))
    evaluation_mode = str(config.get("training", {}).get("evaluation_mode", "predictive"))
    validate_missing_strategy_for_validation(
        str(sensor_prep_cfg.get("missing_strategy", "forward_fill")), evaluation_mode
    )
    validate_missing_strategy_for_validation(
        str(ref_prep_cfg.get("missing_strategy", "forward_fill")), evaluation_mode
    )

    # Build a reference-specific config — optionally disable outlier removal
    if "reference" not in prep_cfg and not bool(prep_cfg.get("apply_to_reference", False)):
        ref_prep_cfg["outlier_method"] = "none"

    ref_clean, ref_summary = preprocess_dataset(
        dataframe=reference_df,
        timestamp_column=ts_col,
        config=ref_prep_cfg,
        exclude_columns=[target_col],
        preserve_outliers=True,
    )
    sen_clean, sen_summary = preprocess_dataset(
        dataframe=sensor_df,
        timestamp_column=ts_col,
        config=sensor_prep_cfg,
        preserve_outliers=True,
    )
    return {
        "reference_processed": ref_clean,
        "sensor_processed": sen_clean,
        "preprocessing_summary": {
            "reference": ref_summary,
            "sensor": sen_summary,
        },
    }


# -----------------------------------------------------------------------
# Stage 3 — Alignment
# -----------------------------------------------------------------------

def run_alignment_stage(
    reference_df: Any,
    sensor_df: Any,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Resample, lag-detect, and merge the two datasets."""
    max_lag_steps = int(config.get("alignment", {}).get("max_lag_steps", 0))
    evaluation_mode = str(config.get("training", {}).get("evaluation_mode", "predictive"))
    if max_lag_steps > 0 and evaluation_mode.strip().lower() != "retrospective":
        raise ValueError(
            "Full-dataset cross-correlation lag detection can use validation observations. "
            "Predictive runs must use alignment.max_lag_steps = 0 until fold-local lag "
            "estimation is enabled; set training.evaluation_mode to 'retrospective' to opt in."
        )
    data_cfg = config["data"]
    ts_col = str(data_cfg["timestamp_column"])
    target_col = str(data_cfg["target_column"])
    sensor_prefix = str(data_cfg.get("sensor_prefix", "sensor"))
    reference_prefix = str(data_cfg.get("reference_prefix", "reference"))

    merged_df, alignment_meta = align_and_merge_datasets(
        reference_df=reference_df,
        sensor_df=sensor_df,
        timestamp_column=ts_col,
        reference_target_column=target_col,
        sensor_prefix=sensor_prefix,
        reference_prefix=reference_prefix,
        config=config["alignment"],
    )
    return {
        "merged_data": merged_df,
        "alignment_metadata": alignment_meta,
    }


# -----------------------------------------------------------------------
# Stage 4 — EDA
# -----------------------------------------------------------------------

def run_eda_stage(
    merged_df: Any,
    config: Dict[str, Any],
    raw_merged_df: Any = None,
) -> Dict[str, Any]:
    """Generate exploratory data analysis outputs."""
    ts_col = str(config["data"]["timestamp_column"])
    return generate_eda_outputs(
        merged_df,
        timestamp_column=ts_col,
        raw_dataframe=raw_merged_df,
    )


# -----------------------------------------------------------------------
# Diagnostics for an empty modelling frame
# -----------------------------------------------------------------------

def diagnose_empty_modelling_frame(
    before: Any,
    timestamp_column: str,
    target_column: str,
    config: Dict[str, Any],
) -> str:
    """Explain why feature engineering left no rows.

    Every path here ends in ``dropna``, so an all-empty target, an empty
    predictor column and over-long lag windows all produce the same result. The
    message used to blame lag and rolling settings unconditionally, which sends
    the user to adjust something irrelevant.
    """
    if target_column not in before.columns:
        return (
            f"Target column '{target_column}' is not in the aligned dataset. "
            "Check the target column name on the Upload step, and that alignment produced it."
        )

    target = pd.to_numeric(before[target_column], errors="coerce")
    if target.notna().sum() == 0:
        return (
            f"Target column '{target_column}' has no usable numeric values after alignment. "
            "Check that the reference CSV's target column holds numbers, and that the two "
            "datasets overlap in time."
        )
    if target.notna().sum() < 3:
        return (
            f"Only {int(target.notna().sum())} row(s) have a usable '{target_column}' value; "
            "at least three are needed. Widen the date range or loosen the alignment settings."
        )

    predictors = [
        c for c in before.select_dtypes(include="number").columns
        if c not in (timestamp_column, target_column)
    ]
    empty_predictors = [c for c in predictors if before[c].notna().sum() == 0]
    if empty_predictors and len(empty_predictors) == len(predictors):
        return (
            "Every predictor column is empty after alignment: "
            + ", ".join(empty_predictors)
            + ". Check that the sensor CSV holds numeric readings."
        )
    if empty_predictors:
        return (
            "These predictor columns are empty, and dropping incomplete rows removed "
            "everything: " + ", ".join(empty_predictors)
            + ". Deselect them on the Variable Selection step."
        )

    fe_cfg = config.get("feature_engineering", {})
    lags = [int(s) for s in fe_cfg.get("lag_steps", []) or []]
    windows = [int(w) for w in fe_cfg.get("rolling_windows", []) or []]
    span = max([*lags, *windows], default=0)
    if span >= len(before):
        return (
            f"The dataset has {len(before)} aligned rows but the largest lag/rolling "
            f"window is {span}, which consumes all of them. Reduce them on the Feature "
            "Engineering step."
        )
    if lags or windows:
        return (
            "Feature engineering removed all rows. Lag steps "
            f"{lags or 'none'} and rolling windows {windows or 'none'} drop the leading "
            f"rows of a {len(before)}-row dataset; reduce them on the Feature Engineering step."
        )
    return (
        f"No complete rows remain from the {len(before)} aligned rows, and no lag or "
        "rolling features are configured. Check for missing values in the selected columns."
    )


# -----------------------------------------------------------------------
# Predictor selection
# -----------------------------------------------------------------------

def screen_leaking_columns(
    dataframe: Any,
    timestamp_column: str,
    target_column: str,
    config: Dict[str, Any],
) -> tuple[Any, "LeakageReport"]:
    """Drop predictors that carry the target or a reference reading.

    Two scans, both before anything derives from these columns: a leaking base
    column would otherwise spawn leaking lag, rolling and interaction columns,
    and the pairwise scan does not scale to a wide engineered frame anyway.

    The first finds columns reconstructing the target, which make the model
    score perfectly while learning nothing
    (``training.include_target_encoding_predictors`` keeps them). The second
    finds columns reconstructing a reference channel -- a
    ``sensor_x - reference_x`` difference for some other variable, which is not
    target leakage but still needs a reading a deployed sensor does not have
    (``training.include_reference_predictors`` keeps them, the same switch that
    governs the reference columns themselves).
    """
    training_cfg = config.get("training", {})
    data_cfg = config.get("data", {})
    reference_prefix = str(data_cfg.get("reference_prefix", "reference"))

    numeric = [
        c for c in dataframe.select_dtypes(include="number").columns
        if c not in (timestamp_column, target_column)
    ]
    combined = LeakageReport()

    if not bool(training_cfg.get("include_target_encoding_predictors", False)):
        combined = find_target_encoding_columns(dataframe, target_column, numeric)

    if not bool(training_cfg.get("include_reference_predictors", False)):
        reference_columns = [
            c for c in dataframe.select_dtypes(include="number").columns
            if str(c).startswith(f"{reference_prefix}_") and c != target_column
        ]
        remaining = [c for c in numeric if c not in combined.excluded]
        if reference_columns and remaining:
            reference_report = find_reference_encoding_columns(
                dataframe, reference_columns, remaining
            )
            for name in reference_report.excluded:
                # Reference channels are dropped later by deployable_feature_subset;
                # what matters here is the derived columns that hide them.
                if name.startswith(f"{reference_prefix}_") or name in combined.reasons:
                    continue
                combined.excluded.append(name)
                combined.reasons[name] = reference_report.reasons[name]
            combined.exact_pairs.extend(reference_report.exact_pairs)

    if not combined.excluded:
        return dataframe, combined
    return dataframe.drop(columns=combined.excluded, errors="ignore"), combined


def deployable_feature_subset(
    dataframe: Any,
    timestamp_column: str,
    target_column: str,
    config: Dict[str, Any],
) -> Optional[List[str]]:
    """Numeric feature columns a deployed sensor could actually supply.

    Columns carrying the reference prefix are measurements from the instrument
    being calibrated *against*. A model that depends on them cannot be applied
    to a sensor running on its own, and its metrics flatter what a deployable
    calibration would achieve, so they are excluded by default. Set
    ``training.include_reference_predictors`` to keep them for a co-location
    study where that is the intent.

    Returns ``None`` when every feature should be used, which is the signal
    ``train_models`` expects for "no subset".
    """
    if bool(config.get("training", {}).get("include_reference_predictors", False)):
        return None

    reference_prefix = str(config["data"].get("reference_prefix", "reference"))
    numeric = dataframe.select_dtypes(include="number").columns.tolist()
    candidates = [c for c in numeric if c not in (timestamp_column, target_column)]
    deployable = [c for c in candidates if not str(c).startswith(f"{reference_prefix}_")]

    # Nothing left to model with — fall back rather than fail.
    return deployable or None


def resolve_ols_predictor(
    feature_columns: List[str],
    target_column: str,
    config: Dict[str, Any],
) -> Optional[str]:
    """The single sensor column OLS Regression is fitted on.

    ``training.ols_predictor`` wins when set. Otherwise the sensor's own reading
    of the target is inferred from the column names (for target
    ``reference_pm25``, the shortest sensor column containing ``pm25``). Returns
    ``None`` when nothing matches; training then explains how to choose one.
    """
    explicit = config.get("training", {}).get("ols_predictor")
    if explicit:
        return str(explicit)
    data_cfg = config.get("data", {})
    reference_prefix = f"{data_cfg.get('reference_prefix', 'reference')}_"
    target_name = (
        target_column[len(reference_prefix):]
        if target_column.startswith(reference_prefix)
        else target_column
    )
    return default_ols_predictor(
        feature_columns, target_name, str(data_cfg.get("sensor_prefix", "sensor"))
    )


def _candidate_feature_columns(
    dataframe: Any,
    timestamp_column: str,
    target_column: str,
    feature_subset: Optional[List[str]],
) -> List[str]:
    if feature_subset:
        return [str(column) for column in feature_subset]
    return [
        str(column) for column in dataframe.select_dtypes(include="number").columns
        if column not in (timestamp_column, target_column)
    ]


# -----------------------------------------------------------------------
# Stage 5 — Feature Engineering + Modelling
# -----------------------------------------------------------------------

def run_modeling_stage(
    merged_df: Any,
    config: Dict[str, Any],
    feature_subset: list | None = None,
) -> Dict[str, Any]:
    """Engineer features, train models, rank them, and produce a calibrated dataset.

    Parameters
    ----------
    feature_subset:
        Optional list of column names to restrict training features.
        When None, all engineered features are used.
    """
    data_cfg = config["data"]
    ts_col = str(data_cfg["timestamp_column"])
    target_col = f"{data_cfg['reference_prefix']}_{data_cfg['target_column']}"

    merged_df, leakage_report = screen_leaking_columns(
        merged_df, ts_col, target_col, config
    )

    featured_df = engineer_sensor_features(
        dataframe=merged_df,
        timestamp_column=ts_col,
        target_column=target_col,
        config=config["feature_engineering"],
        sensor_prefix=str(data_cfg.get("sensor_prefix", "sensor")),
    )
    if featured_df.empty:
        raise ValueError(
            diagnose_empty_modelling_frame(merged_df, ts_col, target_col, config)
        )

    # Time features are ordinary numeric predictors and get scaled with the
    # rest, so they must be part of the frame before the preview is computed.
    featured_df = append_time_features(
        dataframe=featured_df,
        timestamp_column=ts_col,
        config=config["feature_engineering"],
    )

    # Settle the predictor set before previewing, so the preview describes the
    # columns the model will actually scale and nothing else.
    if feature_subset is None:
        feature_subset = deployable_feature_subset(featured_df, ts_col, target_col, config)

    # Normalization is applied *inside* each model (see build_estimator), so the
    # scaler is fit per training fold and ships with the exported model. The
    # frame handed to training therefore stays unscaled; what is computed here
    # is a descriptive preview of what that scaling does.
    norm_cfg = config.get("normalization", {})
    norm_method = str(norm_cfg.get("method", "none"))
    normalization_outputs = None
    if norm_method.strip().lower() != "none":
        norm_cols = feature_subset or [
            c for c in featured_df.select_dtypes(include="number").columns
            if c not in [ts_col, target_col]
        ]
        normalization_outputs = {
            "method": norm_method,
            "columns": norm_cols,
            "summary": get_normalization_summary(
                featured_df,
                normalize_dataset(featured_df, norm_cols, norm_method),
                norm_cols,
            ),
            "preview_only": True,
        }

    results = train_models(
        dataframe=featured_df,
        target_column=target_col,
        timestamp_column=ts_col,
        config=config["training"],
        random_state=int(config.get("app", {}).get("random_state", 42)),
        feature_subset=feature_subset,
        normalization_method=norm_method,
        outlier_method=str(
            config.get("preprocessing", {}).get("sensor", config.get("preprocessing", {}))
            .get("outlier_method", "none")
        ),
        outlier_threshold=float(
            config.get("preprocessing", {}).get("sensor", config.get("preprocessing", {}))
            .get("outlier_threshold", 1.5)
        ),
        ols_predictor=resolve_ols_predictor(
            _candidate_feature_columns(featured_df, ts_col, target_col, feature_subset),
            target_col,
            config,
        ),
    )
    leaderboard = create_leaderboard(results, config["evaluation"])
    best = select_best_model(results, leaderboard)

    predictions = predict_with_model(
        model=best.model,
        dataframe=featured_df,
        target_column=target_col,
        timestamp_column=ts_col,
        feature_names=best.feature_names,
    )
    calibrated = (
        featured_df[[ts_col, target_col]]
        .merge(predictions, on=ts_col, how="left")
        .rename(columns={target_col: "reference_value", "prediction": "calibrated_value"})
    )

    return {
        "featured_data": featured_df,
        "training_results": {r.model_name: r for r in results},
        "training_results_list": results,
        "leaderboard": leaderboard,
        "best_model_name": best.model_name,
        "best_model": best.model,
        "best_model_metrics": best.metrics,
        "calibrated_dataset": calibrated,
        "scaler": fitted_scaler(best.model),
        "normalization_outputs": normalization_outputs,
        "leakage_report": leakage_report,
    }


def train_on_prepared_dataset(
    prepared_df: Any,
    target_column: str,
    config: Dict[str, Any],
    feature_subset: list | None = None,
    normalization_method: str | None = None,
) -> Dict[str, Any]:
    """Train models on an already-prepared dataset.

    Unlike :func:`run_modeling_stage`, this helper assumes feature engineering
    and normalization have already been applied upstream (via the dedicated UI
    steps). It trains, ranks, and produces a calibrated dataset directly from
    ``prepared_df`` without re-engineering or re-scaling, so the user's choices
    in the Variable Selection / Feature Engineering / Normalization steps are
    the single source of truth.

    Parameters
    ----------
    prepared_df:
        Fully prepared modelling dataset (features + timestamp + target).
    target_column:
        Name of the target column to calibrate against.
    config:
        Pipeline configuration dict.
    feature_subset:
        Optional list of feature columns to restrict training.
    normalization_method:
        Scaler to compose into each model. ``prepared_df`` must be unscaled —
        the scaler is fit per training fold and stored inside the fitted model.
        Defaults to ``config["normalization"]["method"]``.

    Returns
    -------
    Dict[str, Any]
        Same keys as :func:`run_modeling_stage`.
    """
    ts_col = str(config["data"]["timestamp_column"])
    if normalization_method is None:
        normalization_method = str(config.get("normalization", {}).get("method", "none"))

    if prepared_df is None or len(prepared_df) == 0:
        raise ValueError("Prepared dataset is empty. Revisit the preparation steps.")
    if target_column not in prepared_df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found in the prepared dataset."
        )

    results = train_models(
        dataframe=prepared_df,
        target_column=target_column,
        timestamp_column=ts_col,
        config=config["training"],
        random_state=int(config.get("app", {}).get("random_state", 42)),
        feature_subset=feature_subset,
        normalization_method=normalization_method,
        outlier_method=str(
            config.get("preprocessing", {}).get("sensor", config.get("preprocessing", {}))
            .get("outlier_method", "none")
        ),
        outlier_threshold=float(
            config.get("preprocessing", {}).get("sensor", config.get("preprocessing", {}))
            .get("outlier_threshold", 1.5)
        ),
        ols_predictor=resolve_ols_predictor(
            _candidate_feature_columns(prepared_df, ts_col, target_column, feature_subset),
            target_column,
            config,
        ),
    )
    leaderboard = create_leaderboard(results, config["evaluation"])
    best = select_best_model(results, leaderboard)

    predictions = predict_with_model(
        model=best.model,
        dataframe=prepared_df,
        target_column=target_column,
        timestamp_column=ts_col,
        feature_names=best.feature_names,
    )
    calibrated = (
        prepared_df[[ts_col, target_column]]
        .merge(predictions, on=ts_col, how="left")
        .rename(columns={target_column: "reference_value", "prediction": "calibrated_value"})
    )

    return {
        "featured_data": prepared_df,
        "training_results": {r.model_name: r for r in results},
        "training_results_list": results,
        "leaderboard": leaderboard,
        "best_model_name": best.model_name,
        "best_model": best.model,
        "best_model_metrics": best.metrics,
        "calibrated_dataset": calibrated,
        "scaler": fitted_scaler(best.model),
        "normalization_outputs": None,
    }


# -----------------------------------------------------------------------
# Stage 6 — Export
# -----------------------------------------------------------------------

def build_export_bundle(
    calibrated_dataset: Any,
    selected_model: Any,
    model_name: str,
    metrics: Dict[str, Any],
    feature_names: list,
    config: Dict[str, Any],
    full_calibrated_dataset: Any = None,
    coefficient_table: Any = None,
    selected_target: Optional[str] = None,
    selected_predictors: Optional[List[str]] = None,
    modelling_objective: Optional[str] = None,
    leaderboard: Any = None,
    training_results: Optional[Dict[str, Any]] = None,
    prepared_dataset: Any = None,
) -> Dict[str, bytes]:
    """Create exportable artefacts for the selected model."""
    bundle = {
        "calibrated_dataset_csv": export_dataframe_csv_bytes(calibrated_dataset),
        "model_pickle": export_model_bytes(selected_model),
        "metrics_json": export_metrics_json_bytes(metrics),
        "all_model_metrics_json": export_all_model_metrics_json_bytes(
            training_results=training_results,
            leaderboard=leaderboard,
            best_model_name=model_name,
        ),
        "config_json": export_config_json_bytes(config),
        "config_yaml": export_config_yaml_bytes(config),
        "metadata_json": export_metadata_json_bytes(
            model_name=model_name,
            features_used=feature_names,
            metrics=metrics,
            config=config,
        ),
        "project_run_json": export_project_run_json_bytes(
            config=config,
            selected_target=selected_target,
            selected_predictors=selected_predictors,
            model_names=list(training_results.keys()) if training_results else [model_name],
            metrics=metrics,
            modelling_objective=modelling_objective,
        ),
    }
    if full_calibrated_dataset is not None:
        bundle["full_calibrated_dataset_csv"] = export_dataframe_csv_bytes(full_calibrated_dataset)

    # PDF report
    pdf_bytes = export_model_summary_report_pdf(
        model_name=model_name,
        metrics=metrics,
        feature_names=feature_names,
        config=config,
        coefficient_table=coefficient_table,
    )
    if pdf_bytes:
        bundle["model_summary_pdf"] = pdf_bytes

    research_pdf_bytes = export_research_report_pdf(
        model_name=model_name,
        metrics=metrics,
        feature_names=feature_names,
        config=config,
        leaderboard=leaderboard,
        training_results=training_results,
        prepared_dataset=prepared_dataset,
        selected_target=selected_target,
        selected_predictors=selected_predictors,
        modelling_objective=modelling_objective,
    )
    if research_pdf_bytes:
        bundle["research_report_pdf"] = research_pdf_bytes

    return bundle


# -----------------------------------------------------------------------
# Full pipeline (non-interactive)
# -----------------------------------------------------------------------

def run_full_pipeline(
    reference_source: Any,
    sensor_source: Any,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Run the complete calibration pipeline end to end."""
    data = load_input_data(reference_source, sensor_source, config)
    preprocess = run_preprocessing_stage(
        data["reference_raw"], data["sensor_raw"], config
    )
    alignment = run_alignment_stage(
        preprocess["reference_processed"], preprocess["sensor_processed"], config
    )
    eda = run_eda_stage(alignment["merged_data"], config)
    modeling = run_modeling_stage(alignment["merged_data"], config)

    best_result = modeling["training_results"][modeling["best_model_name"]]

    export = build_export_bundle(
        calibrated_dataset=modeling["calibrated_dataset"],
        selected_model=modeling["best_model"],
        model_name=modeling["best_model_name"],
        metrics=modeling["best_model_metrics"],
        feature_names=best_result.feature_names,
        config=config,
        leaderboard=modeling["leaderboard"],
        training_results=modeling["training_results"],
        prepared_dataset=modeling["featured_data"],
    )
    return {
        **data,
        **preprocess,
        **alignment,
        **eda,
        **modeling,
        **export,
    }
