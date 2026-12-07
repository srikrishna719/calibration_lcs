"""Applying a fitted model to a sensor that was never co-located.

This is deployment, not training, so the properties worth pinning are the ones
that would quietly turn it back into training: a refitted scaler, a feature set
taken from the uploaded file, or rows silently dropped from somebody's data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from calisenseaq.models.train import fitted_scaler
from calisenseaq.modules.apply_calibration import (
    ROW_ID,
    apply_calibration,
    apply_sensor_prefix,
    calibrated_column_name,
    describe_missing_features,
    format_time_step,
    prepare_inference_frame,
    time_step_mismatch_note,
    typical_time_step,
)
from calisenseaq.pipeline.run_pipeline import run_modeling_stage

TARGET, TIMESTAMP = "reference_pm25", "timestamp"


@pytest.fixture(scope="module")
def trained(merged, _base_config):
    """A fitted model with a scaler composed into it, as the UI produces.

    Goes through run_modeling_stage so the deployable feature subset applies:
    reference columns are excluded, which is what makes the model applicable to
    a sensor that has no reference beside it.
    """
    from copy import deepcopy

    cfg = deepcopy(_base_config)
    cfg["training"]["selected_models"] = ["ridge"]
    cfg["normalization"]["method"] = "standard"
    out = run_modeling_stage(merged, cfg)
    return out["training_results"]["ridge"], cfg, out


@pytest.fixture
def upload(sensor_csv) -> pd.DataFrame:
    """A raw file from an uncalibrated sensor: no reference, no prefixes."""
    return pd.read_csv(sensor_csv)


class TestNothingIsFitted:
    def test_the_scaler_is_not_refitted_on_the_new_sensor(self, trained, upload):
        """A refit would move the learned means toward the new sensor's scale."""
        result, cfg, _ = trained
        before = np.array(fitted_scaler(result.model).mean_, copy=True)

        off_scale = upload.copy()
        off_scale["pm25_raw"] = off_scale["pm25_raw"] * 10 + 500
        apply_calibration(off_scale, result.model, result.feature_names, cfg)

        after = np.array(fitted_scaler(result.model).mean_, copy=True)
        assert np.allclose(before, after)

    def test_an_off_scale_upload_changes_only_its_own_predictions(self, trained, upload):
        result, cfg, _ = trained
        baseline = apply_calibration(upload, result.model, result.feature_names, cfg)
        off_scale = upload.copy()
        off_scale["pm25_raw"] = off_scale["pm25_raw"] * 10 + 500
        shifted = apply_calibration(off_scale, result.model, result.feature_names, cfg)

        column = baseline.calibrated_column
        assert not np.allclose(
            baseline.dataset[column].dropna(), shifted.dataset[column].dropna()
        )

    def test_predictions_match_the_training_path_exactly(self, trained, upload):
        """Same rows through the deployment path must give the same numbers."""
        result, cfg, out = trained
        applied = apply_calibration(upload, result.model, result.feature_names, cfg)

        produced = applied.dataset.assign(
            timestamp=pd.to_datetime(applied.dataset[TIMESTAMP])
        )[[TIMESTAMP, applied.calibrated_column]]
        expected = out["calibrated_dataset"][[TIMESTAMP, "calibrated_value"]]
        joined = expected.merge(produced, on=TIMESTAMP, how="inner")

        assert len(joined) > 50, "no overlap, so this test proves nothing"
        assert np.allclose(joined["calibrated_value"], joined[applied.calibrated_column])


class TestRequiredFeatures:
    def test_a_missing_feature_is_named_and_nothing_is_fabricated(self, trained, upload):
        result, cfg, _ = trained
        with pytest.raises(ValueError, match="sensor_temperature"):
            apply_calibration(
                upload.drop(columns=["temperature"]), result.model, result.feature_names, cfg
            )

    def test_the_error_names_the_raw_column_to_supply(self, trained, upload):
        result, cfg, _ = trained
        with pytest.raises(ValueError, match="supply a 'temperature' column"):
            apply_calibration(
                upload.drop(columns=["temperature"]), result.model, result.feature_names, cfg
            )

    def test_several_missing_features_are_all_reported(self):
        message = describe_missing_features(["sensor_temp", "sensor_rh"], "sensor")
        assert "sensor_temp" in message and "sensor_rh" in message
        assert message.startswith("Required features")

    def test_a_single_missing_feature_reads_as_singular(self):
        assert describe_missing_features(["sensor_temp"], "sensor").startswith(
            "Required feature "
        )

    def test_a_missing_timestamp_column_is_refused(self, trained, upload):
        result, cfg, _ = trained
        with pytest.raises(ValueError, match="Timestamp column 'timestamp' is missing"):
            apply_calibration(
                upload.drop(columns=[TIMESTAMP]), result.model, result.feature_names, cfg
            )

    def test_an_empty_upload_is_refused(self, trained):
        result, cfg, _ = trained
        with pytest.raises(ValueError, match="empty"):
            apply_calibration(pd.DataFrame(), result.model, result.feature_names, cfg)

    def test_a_model_without_feature_names_is_refused(self, trained, upload):
        result, cfg, _ = trained
        with pytest.raises(ValueError, match="no feature names"):
            apply_calibration(upload, result.model, [], cfg)


class TestRowsArePreserved:
    def test_every_uploaded_row_comes_back(self, trained, upload):
        result, cfg, _ = trained
        applied = apply_calibration(upload, result.model, result.feature_names, cfg)
        assert len(applied.dataset) == len(upload) == applied.total_rows

    def test_the_original_columns_are_untouched(self, trained, upload):
        result, cfg, _ = trained
        applied = apply_calibration(upload, result.model, result.feature_names, cfg)
        for column in upload.columns:
            assert applied.dataset[column].equals(upload[column]), column

    def test_the_timestamp_is_returned_exactly_as_uploaded(self, trained, upload):
        """Parsing happens on a working copy; the user's column is not rewritten."""
        result, cfg, _ = trained
        applied = apply_calibration(upload, result.model, result.feature_names, cfg)
        assert applied.dataset[TIMESTAMP].tolist() == upload[TIMESTAMP].tolist()

    def test_warm_up_rows_are_nan_rather_than_dropped(self, merged, _base_config, upload):
        """Lag features need earlier rows; those rows must not vanish."""
        from copy import deepcopy

        cfg = deepcopy(_base_config)
        cfg["training"]["selected_models"] = ["ridge"]
        cfg["feature_engineering"]["lag_steps"] = [1, 2]
        result = run_modeling_stage(merged, cfg)["training_results"]["ridge"]

        applied = apply_calibration(upload.head(20), result.model, result.feature_names, cfg)
        assert applied.total_rows == 20
        assert len(applied.dataset) == 20
        assert applied.failed_rows == 2, "two rows of lag warm-up expected"
        assert applied.calibrated_rows == 18
        assert applied.dataset[applied.calibrated_column].head(2).isna().all()
        assert applied.notes, "unexplained NaN rows should be reported"

    def test_counts_add_up(self, trained, upload):
        result, cfg, _ = trained
        applied = apply_calibration(upload, result.model, result.feature_names, cfg)
        assert applied.calibrated_rows + applied.failed_rows == applied.total_rows

    def test_repeated_timestamps_are_refused_not_guessed(self, trained, upload):
        result, cfg, _ = trained
        doubled = pd.concat([upload.head(5), upload.head(5)], ignore_index=True)
        with pytest.raises(ValueError, match="repeat a timestamp"):
            apply_calibration(doubled, result.model, result.feature_names, cfg)


class TestExtraColumns:
    def test_extra_columns_are_preserved_and_ignored(self, trained, upload):
        result, cfg, _ = trained
        extra = upload.copy()
        extra["site_name"] = "Depot"
        extra["battery_pct"] = 88

        applied = apply_calibration(extra, result.model, result.feature_names, cfg)
        assert "site_name" in applied.dataset.columns
        assert "battery_pct" in applied.dataset.columns
        assert set(applied.ignored_columns) >= {"site_name", "battery_pct"}

    def test_extra_columns_do_not_change_the_numbers(self, trained, upload):
        result, cfg, _ = trained
        plain = apply_calibration(upload, result.model, result.feature_names, cfg)
        extra = upload.copy()
        extra["battery_pct"] = 88
        decorated = apply_calibration(extra, result.model, result.feature_names, cfg)

        column = plain.calibrated_column
        assert np.allclose(
            plain.dataset[column].fillna(-1), decorated.dataset[column].fillna(-1)
        )

    def test_a_reference_column_in_the_upload_cannot_reach_the_model(self, trained, upload):
        """Deployment files sometimes carry a stray reference reading."""
        result, cfg, _ = trained
        plain = apply_calibration(upload, result.model, result.feature_names, cfg)

        leaky = upload.copy()
        leaky[TARGET] = 999.0
        contaminated = apply_calibration(leaky, result.model, result.feature_names, cfg)

        column = plain.calibrated_column
        assert np.allclose(
            plain.dataset[column].fillna(-1), contaminated.dataset[column].fillna(-1)
        ), "a reference column changed the predictions"
        assert TARGET in contaminated.ignored_columns


class TestOutputNaming:
    @pytest.mark.parametrize("target,expected", [
        ("pm25", "pm25_calibrated"),
        ("pm10", "pm10_calibrated"),
        ("no2", "no2_calibrated"),
    ])
    def test_the_column_follows_the_configured_target(self, _base_config, target, expected):
        from copy import deepcopy

        cfg = deepcopy(_base_config)
        cfg["data"]["target_column"] = target
        assert calibrated_column_name(cfg) == expected

    def test_an_existing_column_of_that_name_is_not_overwritten(self, trained, upload):
        result, cfg, _ = trained
        clashing = upload.copy()
        clashing["pm25_calibrated"] = -1.0

        applied = apply_calibration(clashing, result.model, result.feature_names, cfg)
        assert applied.calibrated_column == "pm25_calibrated_new"
        assert (applied.dataset["pm25_calibrated"] == -1.0).all()
        assert applied.notes


class TestSchemaMatching:
    def test_raw_columns_gain_the_sensor_prefix(self):
        frame = pd.DataFrame({"timestamp": [1], "pm25": [2.0], "temp": [3.0]})
        renamed, mapping = apply_sensor_prefix(frame, ["timestamp"], "sensor")
        assert list(renamed.columns) == ["timestamp", "sensor_pm25", "sensor_temp"]
        assert mapping == {"pm25": "sensor_pm25", "temp": "sensor_temp"}

    def test_already_prefixed_columns_are_left_alone(self):
        """A file exported from this app must round-trip."""
        frame = pd.DataFrame({"timestamp": [1], "sensor_pm25": [2.0]})
        renamed, mapping = apply_sensor_prefix(frame, ["timestamp"], "sensor")
        assert list(renamed.columns) == ["timestamp", "sensor_pm25"]
        assert mapping == {}

    def test_a_custom_prefix_is_honoured(self):
        frame = pd.DataFrame({"timestamp": [1], "pm25": [2.0]})
        renamed, _ = apply_sensor_prefix(frame, ["timestamp"], "lcs")
        assert "lcs_pm25" in renamed.columns

    def test_excluded_columns_are_never_prefixed(self):
        frame = pd.DataFrame({"timestamp": [1], ROW_ID: ["r0"], "pm25": [2.0]})
        renamed, _ = apply_sensor_prefix(frame, ["timestamp", ROW_ID], "sensor")
        assert ROW_ID in renamed.columns

    def test_the_row_key_is_non_numeric_so_it_cannot_become_a_feature(self, trained, upload):
        """select_feature_columns picks numeric columns; a string key is invisible."""
        _, cfg, _ = trained
        prepared, _ = prepare_inference_frame(upload, cfg)
        assert ROW_ID in prepared.columns
        assert not pd.api.types.is_numeric_dtype(prepared[ROW_ID])

    def test_preparation_produces_the_training_feature_names(self, trained, upload):
        result, cfg, _ = trained
        prepared, _ = prepare_inference_frame(upload, cfg)
        assert set(result.feature_names).issubset(prepared.columns)


class TestModelsThatCannotBeDeployed:
    def test_a_model_trained_on_reference_columns_fails_clearly(self, merged, _base_config, upload):
        """include_reference_predictors is opt-in and makes a model undeployable.

        A deployed sensor has no reference beside it, so the honest outcome is a
        named error rather than a number produced from a substituted value.
        """
        from copy import deepcopy

        cfg = deepcopy(_base_config)
        cfg["training"]["selected_models"] = ["ridge"]
        cfg["training"]["include_reference_predictors"] = True
        result = run_modeling_stage(merged, cfg)["training_results"]["ridge"]

        assert any(f.startswith("reference_") for f in result.feature_names)
        with pytest.raises(ValueError, match="reference_"):
            apply_calibration(upload, result.model, result.feature_names, cfg)


class TestTimeStepCheck:
    """Nothing is resampled at deployment, so a different interval is reported."""

    @staticmethod
    def _times(freq, periods=48):
        return pd.date_range("2025-01-01", periods=periods, freq=freq)

    def test_the_typical_step_ignores_gaps_and_repeats(self):
        times = list(self._times("1h", 10)) + [pd.Timestamp("2025-01-03")]
        assert typical_time_step(times + times[:2]) == pd.Timedelta("1h")

    def test_too_few_timestamps_give_no_step(self):
        assert typical_time_step([pd.Timestamp("2025-01-01")]) is None
        assert time_step_mismatch_note(self._times("1h"), ["2025-01-01"]) is None

    @pytest.mark.parametrize(
        "step, text",
        [("1h", "1 h"), ("15min", "15 min"), ("30s", "30 s"), ("90min", "1.5 h"),
         ("1D", "1 day"), ("2D", "2 days")],
    )
    def test_steps_are_formatted_for_people(self, step, text):
        assert format_time_step(pd.Timedelta(step)) == text

    def test_matching_or_jittered_steps_raise_no_note(self):
        assert time_step_mismatch_note(self._times("1h"), self._times("1h")) is None
        assert time_step_mismatch_note(self._times("1h"), self._times("65min")) is None

    def test_a_different_step_is_named_in_the_note(self):
        note = time_step_mismatch_note(self._times("1h"), self._times("1min"))
        assert note is not None
        assert "1 min" in note and "trained on data at 1 h" in note

    def test_the_sample_upload_matches_training(self, trained, upload):
        result, cfg, _ = trained
        applied = apply_calibration(
            upload, result.model, result.feature_names, cfg,
            training_timestamps=result.full_predictions["timestamp"],
        )
        assert not any("time step" in note for note in applied.notes)

    def test_a_thinned_upload_is_flagged_but_still_calibrated(self, trained, upload):
        result, cfg, _ = trained
        every_third = upload.iloc[::3].reset_index(drop=True)
        applied = apply_calibration(
            every_third, result.model, result.feature_names, cfg,
            training_timestamps=result.full_predictions["timestamp"],
        )
        assert any("typical time step is 3 h" in note for note in applied.notes)
        assert applied.total_rows == len(every_third)

    def test_without_training_timestamps_nothing_is_checked(self, trained, upload):
        result, cfg, _ = trained
        applied = apply_calibration(
            upload.iloc[::3].reset_index(drop=True), result.model, result.feature_names, cfg,
        )
        assert not any("time step" in note for note in applied.notes)
