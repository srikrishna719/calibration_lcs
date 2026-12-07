"""Apply an already-fitted calibration model to a new, uncalibrated sensor.

This is the deployment half of the workflow. Training co-locates one sensor with
a reference instrument; this module takes the model that came out of it and runs
it over a *different* sensor that was never co-located, producing calibrated
values for data the model has never seen.

Nothing here fits. The scaler chosen on the Normalization step is composed into
the fitted estimator by :func:`models.train.build_estimator`, so it travels
inside ``model`` and is applied through ``transform`` when ``model.predict``
runs -- there is no second scaler to manage, and no path by which the uploaded
file can influence the model.

The inference chain mirrors training, reusing the same functions:

    raw upload
    -> parse_and_normalize_timestamps   (modules.data_loader)
    -> clean_missing_values             (modules.preprocessing, sensor settings)
    -> sensor prefix                    (what alignment applies during training)
    -> engineer_sensor_features         (modules.feature_engineering)
    -> append_time_features             (modules.feature_engineering)
    -> predict_with_model               (models.predict, feature_names in fit order)

Three deliberate differences from the training path, all because this is
deployment data rather than a training sample:

* **No outlier removal.** On the training side an outlier row is noise worth
  dropping. Here it is a measurement someone needs a number for, and dropping it
  would silently shorten the user's file. Missing-value handling still uses the
  configured sensor strategy.
* **No resampling or lag alignment.** Both exist to line the sensor up against a
  reference, and there is no reference here. Resampling would also change the row
  count of the file the user uploaded.
* **Repeated timestamps are always refused**, whatever ``duplicate_timestamps``
  says, because a single deployed sensor should not report twice for one instant
  and the alternative is guessing which row the user meant.

Rows that cannot be calibrated -- the lag/rolling warm-up at the start of a file,
or rows still missing a required input -- come back as NaN rather than
disappearing, and are counted.

Because nothing is resampled, a file recorded at a different interval from the
training data is calibrated row by row as it stands. Lag and rolling features
then span different lengths of time than they did in training, so when the
training timestamps are supplied, a differing time step is reported as a note.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

import pandas as pd

#: How far the two typical time steps may differ, as a ratio, before a note is
#: raised. Sensor clocks jitter, so an exact match is not expected.
TIME_STEP_TOLERANCE = 1.25

from calisenseaq.models.predict import predict_with_model
from calisenseaq.modules.data_loader import parse_and_normalize_timestamps
from calisenseaq.modules.feature_engineering import append_time_features, engineer_sensor_features
from calisenseaq.modules.preprocessing import clean_missing_values, get_numeric_columns

#: Internal row key, carried through preparation so predictions can be matched
#: back to the exact uploaded rows that produced them. Deliberately a string:
#: ``select_feature_columns`` picks numeric columns, so this can never be
#: mistaken for a feature, and it is never NaN so it cannot trip a ``dropna``.
ROW_ID = "__calisense_row_id__"


@dataclass
class ApplyCalibrationResult:
    """Outcome of applying a fitted model to an uncalibrated dataset."""

    dataset: pd.DataFrame
    calibrated_column: str
    total_rows: int
    calibrated_rows: int
    failed_rows: int
    #: Uploaded column -> the name it was given to match the training schema.
    renamed_columns: Dict[str, str] = field(default_factory=dict)
    #: Uploaded columns preserved in the output but not used by the model.
    ignored_columns: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


def calibrated_column_name(config: Dict[str, Any]) -> str:
    """Name of the appended column, derived from the configured target.

    ``pm25`` gives ``pm25_calibrated`` and ``pm10`` gives ``pm10_calibrated``;
    the pollutant is never hard-coded.
    """
    return f"{str(config['data']['target_column']).strip()}_calibrated"


def training_target_column(config: Dict[str, Any]) -> str:
    """The prefixed target name training used, e.g. ``reference_pm25``."""
    data_cfg = config["data"]
    return f"{data_cfg['reference_prefix']}_{data_cfg['target_column']}"


def apply_sensor_prefix(
    dataframe: pd.DataFrame,
    exclude: Iterable[str],
    sensor_prefix: str,
) -> tuple[pd.DataFrame, Dict[str, str]]:
    """Rename columns the way alignment does during training.

    Training never shows the model a bare ``pm25``: alignment prefixes every
    non-timestamp sensor column, so the model was fitted on ``sensor_pm25``. A
    deployment file arrives unprefixed, so the same rename has to happen here or
    nothing would match.

    Columns already carrying the prefix are left alone, so a file exported from
    this app round-trips instead of becoming ``sensor_sensor_pm25``.
    """
    prefix = f"{str(sensor_prefix).rstrip('_')}_"
    skip = set(exclude)
    mapping = {
        column: f"{prefix}{column}"
        for column in dataframe.columns
        if column not in skip and not str(column).startswith(prefix)
    }
    return dataframe.rename(columns=mapping), mapping


def missing_model_features(
    frame: pd.DataFrame,
    feature_names: Sequence[str],
) -> List[str]:
    """Model features absent from a prepared frame, in fit order."""
    return [str(name) for name in feature_names if str(name) not in frame.columns]


def describe_missing_features(missing: Sequence[str], sensor_prefix: str) -> str:
    """Error text naming what is missing and the column that would supply it."""
    prefix = f"{str(sensor_prefix).rstrip('_')}_"
    parts = []
    for name in missing:
        text = str(name)
        if text.startswith(prefix):
            parts.append(f"'{text}' (supply a '{text[len(prefix):]}' column)")
        else:
            parts.append(f"'{text}'")
    lead = "Required feature" if len(parts) == 1 else "Required features"
    return (
        f"{lead} {', '.join(parts)} missing from the uploaded dataset. "
        f"The sensor prefix '{prefix}' is applied automatically, so upload the "
        "raw channel names."
    )


def typical_time_step(timestamps: Iterable[Any]) -> Optional[pd.Timedelta]:
    """Median gap between consecutive distinct timestamps, or None if under two.

    The median, not the mean, so a few gaps in the record do not move it.
    """
    parsed = pd.to_datetime(pd.Series(list(timestamps)), errors="coerce").dropna()
    distinct = parsed.drop_duplicates().sort_values()
    if len(distinct) < 2:
        return None
    step = distinct.diff().dropna().median()
    return step if step > pd.Timedelta(0) else None


def format_time_step(step: pd.Timedelta) -> str:
    """Readable time step: ``1 h``, ``15 min``, ``30 s``, ``1.5 h``, ``2 days``."""
    seconds = step.total_seconds()
    for size, unit in ((86400, "days"), (3600, "h"), (60, "min"), (1, "s")):
        if seconds >= size:
            value = seconds / size
            text = f"{value:.0f}" if abs(value - round(value)) < 0.05 else f"{value:.1f}"
            if unit == "days" and text == "1":
                unit = "day"
            return f"{text} {unit}"
    return f"{seconds:g} s"


def time_step_mismatch_note(
    training_timestamps: Iterable[Any],
    new_timestamps: Iterable[Any],
    tolerance: float = TIME_STEP_TOLERANCE,
) -> Optional[str]:
    """Return a note when the new file's time step differs from training's.

    None when the steps agree within ``tolerance`` (a ratio), or when either
    side has too few timestamps to tell.
    """
    trained = typical_time_step(training_timestamps)
    new = typical_time_step(new_timestamps)
    if trained is None or new is None:
        return None
    ratio = new / trained
    if 1 / tolerance <= ratio <= tolerance:
        return None
    trained_text, new_text = format_time_step(trained), format_time_step(new)
    return (
        f"This file's typical time step is {new_text}, but the model was trained on data "
        f"at {trained_text}. Apply Calibration does not resample, so lag and rolling "
        "features cover different lengths of time than in training, and the results may "
        "not match the validation scores. For comparable results, resample the file to "
        f"{trained_text} before uploading."
    )


def prepare_inference_frame(
    raw_dataframe: pd.DataFrame,
    config: Dict[str, Any],
) -> tuple[pd.DataFrame, Dict[str, str]]:
    """Take an uploaded sensor file to the schema the model was fitted on.

    Returns the prepared frame (carrying :data:`ROW_ID`) and the rename mapping
    applied. Separated from :func:`apply_calibration` so the preparation can be
    tested without a fitted model.
    """
    data_cfg = config["data"]
    ts_col = str(data_cfg["timestamp_column"])
    sensor_prefix = str(data_cfg.get("sensor_prefix", "sensor"))

    if ts_col not in raw_dataframe.columns:
        raise ValueError(
            f"Timestamp column '{ts_col}' is missing from the uploaded dataset. "
            "It is needed to match calibrated values back to your rows."
        )

    work = raw_dataframe.copy()
    work[ROW_ID] = [f"r{i}" for i in range(len(work))]

    # Repeated timestamps are refused rather than resolved; see the module
    # docstring. Parsing happens on this copy, so the user's own timestamp
    # column is never rewritten in the output.
    work, _ = parse_and_normalize_timestamps(
        dataframe=work,
        timestamp_column=ts_col,
        timezone=str(data_cfg.get("timezone", "UTC")),
        duplicate_strategy="error",
        dataset_name="Uncalibrated sensor dataset",
    )

    # The sensor-side missing-value strategy from the existing config. Outlier
    # removal is deliberately not applied; see the module docstring.
    preprocessing_cfg = config.get("preprocessing", {}) or {}
    sensor_cfg = preprocessing_cfg.get("sensor", preprocessing_cfg) or {}
    work = clean_missing_values(
        dataframe=work,
        timestamp_column=ts_col,
        numeric_columns=get_numeric_columns(dataframe=work, exclude=[ts_col]),
        method=str(sensor_cfg.get("missing_strategy", "linear_interpolation_forward_fill")),
    )

    work, renamed = apply_sensor_prefix(work, [ts_col, ROW_ID], sensor_prefix)

    fe_cfg = config.get("feature_engineering", {}) or {}
    work = engineer_sensor_features(
        dataframe=work,
        timestamp_column=ts_col,
        target_column=training_target_column(config),
        config=fe_cfg,
        sensor_prefix=sensor_prefix,
    )
    work = append_time_features(dataframe=work, timestamp_column=ts_col, config=fe_cfg)
    return work, renamed


def apply_calibration(
    raw_dataframe: pd.DataFrame,
    model: Any,
    feature_names: Sequence[str],
    config: Dict[str, Any],
    training_timestamps: Optional[Iterable[Any]] = None,
) -> ApplyCalibrationResult:
    """Run a fitted calibration model over an uncalibrated sensor dataset.

    Parameters
    ----------
    raw_dataframe:
        The uploaded file, exactly as read. It is never modified; the returned
        dataset is this frame plus one appended column.
    model:
        A fitted estimator from ``TrainingResult.model`` -- normally a sklearn
        ``Pipeline`` carrying the scaler. Only ``predict`` is called on it.
    feature_names:
        ``TrainingResult.feature_names``: the columns the model was fitted on,
        in fit order.
    config:
        The pipeline config, so preprocessing, feature engineering and naming
        match what training did.
    training_timestamps:
        Optional timestamps of the modelling rows, e.g.
        ``TrainingResult.full_predictions["timestamp"]``. When given, a note is
        added if the upload's typical time step differs from training's.

    Raises
    ------
    ValueError
        If the dataset is empty, the timestamp column is absent, or a required
        model feature cannot be supplied. Nothing is fabricated to fill a gap.
    """
    if raw_dataframe is None or raw_dataframe.empty:
        raise ValueError("The uploaded dataset is empty.")

    feature_names = [str(name) for name in feature_names]
    if not feature_names:
        raise ValueError(
            "The selected model carries no feature names, so there is nothing to "
            "apply. Re-run the Modelling step."
        )

    sensor_prefix = str(config["data"].get("sensor_prefix", "sensor"))
    ts_col = str(config["data"]["timestamp_column"])
    notes: List[str] = []

    original = raw_dataframe.copy()
    total_rows = len(original)

    prepared, renamed = prepare_inference_frame(original, config)

    if training_timestamps is not None:
        step_note = time_step_mismatch_note(training_timestamps, prepared[ts_col])
        if step_note:
            notes.append(step_note)

    missing = missing_model_features(prepared, feature_names)
    if missing:
        raise ValueError(describe_missing_features(missing, sensor_prefix))

    # predict_with_model selects exactly feature_names in fit order, so columns
    # the model does not use -- including any reference or target column that
    # happened to be in the upload -- cannot reach the estimator.
    predictions = predict_with_model(
        model=model,
        dataframe=prepared,
        target_column=training_target_column(config),
        timestamp_column=ts_col,
        feature_names=feature_names,
    )

    calibrated_column = calibrated_column_name(config)
    if calibrated_column in original.columns:
        calibrated_column = f"{calibrated_column}_new"
        notes.append(
            "The upload already had a column with the calibrated name, so the "
            f"result was written to '{calibrated_column}' rather than overwriting it."
        )

    # Predictions are positionally aligned with ``prepared``; ROW_ID says which
    # uploaded row each one came from. Rows that preparation dropped simply have
    # no entry and stay NaN.
    by_row = pd.Series(
        predictions["prediction"].to_numpy(),
        index=pd.Index(prepared[ROW_ID].to_numpy()),
    )
    result = original.copy()
    result[calibrated_column] = pd.Index(
        [f"r{i}" for i in range(total_rows)]
    ).map(by_row)

    calibrated_rows = int(result[calibrated_column].notna().sum())
    failed_rows = total_rows - calibrated_rows
    if failed_rows:
        notes.append(
            f"{failed_rows} row(s) could not be calibrated and are NaN. Lag and "
            "rolling features need earlier rows, so the start of a file is the "
            "usual cause; rows still missing a required input are the other."
        )

    ignored = [
        column for column in original.columns
        if column != ts_col and renamed.get(column, column) not in feature_names
    ]

    return ApplyCalibrationResult(
        dataset=result,
        calibrated_column=calibrated_column,
        total_rows=total_rows,
        calibrated_rows=calibrated_rows,
        failed_rows=failed_rows,
        renamed_columns=renamed,
        ignored_columns=ignored,
        notes=notes,
    )
