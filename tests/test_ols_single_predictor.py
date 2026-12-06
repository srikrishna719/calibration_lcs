"""OLS Regression is the one-predictor calibration line; MLR uses all predictors.

The two used to fit the same statsmodels model on the same columns, so they
returned identical results. In air-quality calibration "OLS" conventionally means
the reference regressed on the sensor's own reading, and "MLR" adds temperature,
humidity and the other predictors. These tests pin that difference down.
"""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

from calisenseaq.config.validation import ConfigError, validate_config
from calisenseaq.models.train import default_ols_predictor
from calisenseaq.modules.exporter import export_model_bytes
from calisenseaq.pipeline.run_pipeline import (
    resolve_ols_predictor,
    run_modeling_stage,
    train_on_prepared_dataset,
)

TARGET = "reference_pm25"

SENSOR_COLUMNS = ["sensor_pm25_raw", "sensor_temperature", "sensor_humidity", "sensor_voc"]


class TestDefaultPredictor:
    def test_picks_the_sensor_reading_of_the_target(self):
        columns = ["sensor_temperature", "sensor_pm25_raw_lag_1", "sensor_pm25_raw", "sensor_humidity"]
        assert default_ols_predictor(columns, "pm25") == "sensor_pm25_raw"

    def test_matches_case_insensitively(self):
        assert default_ols_predictor(["Sensor_PM25", "sensor_rh"], "pm25") == "Sensor_PM25"

    def test_ignores_columns_without_the_sensor_prefix(self):
        assert default_ols_predictor(["reference_pm25", "pm25_flag"], "pm25") is None

    def test_returns_none_when_nothing_matches(self):
        assert default_ols_predictor(["sensor_temperature"], "no2") is None

    def test_config_value_wins_over_the_name_match(self, config):
        config["training"]["ols_predictor"] = "sensor_humidity"
        assert resolve_ols_predictor(SENSOR_COLUMNS, TARGET, config) == "sensor_humidity"

    def test_strips_the_reference_prefix_from_the_target(self, config):
        config["training"]["ols_predictor"] = None
        assert resolve_ols_predictor(SENSOR_COLUMNS, TARGET, config) == "sensor_pm25_raw"


class TestOlsAndMlrDiffer:
    @pytest.fixture
    def results(self, merged, config_factory):
        cfg = config_factory(["ols_regression", "multiple_linear_regression"])
        return train_on_prepared_dataset(
            merged, TARGET, cfg, feature_subset=SENSOR_COLUMNS
        )["training_results"]

    def test_ols_is_fitted_on_one_sensor_column(self, results):
        ols = results["ols_regression"]
        assert ols.feature_names == ["sensor_pm25_raw"]
        assert list(ols.coefficient_table["Variable"]) == ["const", "sensor_pm25_raw"]

    def test_mlr_is_fitted_on_every_predictor(self, results):
        assert results["multiple_linear_regression"].feature_names == SENSOR_COLUMNS

    def test_their_predictions_differ(self, results):
        ols = results["ols_regression"].validation_predictions["predicted"]
        mlr = results["multiple_linear_regression"].validation_predictions["predicted"]
        assert not np.allclose(ols, mlr)

    def test_both_report_statistical_inference(self, results):
        for name in ("ols_regression", "multiple_linear_regression"):
            assert results[name].p_values, name

    def test_exported_ols_model_predicts_from_the_full_feature_frame(self, results, merged):
        # Apply-calibration and the exporter hand models TrainingResult.feature_names.
        ols = results["ols_regression"]
        model = pickle.loads(export_model_bytes(ols.model))
        preds = model.predict(merged[ols.feature_names])
        assert np.isfinite(preds).all()


class TestOlsPredictorChoice:
    def test_explicit_predictor_is_used(self, merged, config_factory):
        cfg = config_factory(["ols_regression"], ols_predictor="sensor_humidity")
        result = train_on_prepared_dataset(merged, TARGET, cfg)["training_results"]["ols_regression"]
        assert result.feature_names == ["sensor_humidity"]

    def test_predictor_outside_the_feature_subset_is_rejected(self, merged, config_factory):
        cfg = config_factory(["ols_regression"], ols_predictor="sensor_voc")
        with pytest.raises(ValueError, match="not among the training features"):
            train_on_prepared_dataset(
                merged, TARGET, cfg, feature_subset=["sensor_pm25_raw", "sensor_humidity"]
            )

    def test_no_match_and_no_choice_explains_what_to_set(self, merged, config_factory):
        renamed = merged.rename(columns={"sensor_pm25_raw": "sensor_particles"})
        cfg = config_factory(["ols_regression"], ols_predictor=None)
        with pytest.raises(ValueError, match="training.ols_predictor"):
            train_on_prepared_dataset(renamed, TARGET, cfg)

    def test_no_match_is_fine_when_ols_is_not_selected(self, merged, config_factory):
        renamed = merged.rename(columns={"sensor_pm25_raw": "sensor_particles"})
        cfg = config_factory(["multiple_linear_regression"], ols_predictor=None)
        out = train_on_prepared_dataset(renamed, TARGET, cfg)
        assert "multiple_linear_regression" in out["training_results"]

    def test_full_modelling_stage_infers_the_predictor(self, merged, config_factory):
        cfg = config_factory(["ols_regression"])
        out = run_modeling_stage(merged, cfg)
        assert out["training_results"]["ols_regression"].feature_names == ["sensor_pm25_raw"]
        assert out["calibrated_dataset"]["calibrated_value"].notna().all()


class TestConfigValidation:
    @pytest.mark.parametrize("bad", ["", "   ", 3, ["sensor_pm25_raw"]])
    def test_rejects_a_value_that_is_not_one_column_name(self, _base_config, bad):
        cfg = {**_base_config, "training": {**_base_config["training"], "ols_predictor": bad}}
        with pytest.raises(ConfigError, match="ols_predictor"):
            validate_config(cfg)

    def test_default_is_null(self, _base_config):
        assert _base_config["training"]["ols_predictor"] is None
