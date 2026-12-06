"""Regression tests for fold-local outlier handling and causal feature inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from calisenseaq.models.train import fitted_outlier_clipper, train_models
from calisenseaq.modules.feature_engineering import create_lag_features
from calisenseaq.modules.model_preprocessing import FoldOutlierClipper


def test_validation_extremes_do_not_change_fitted_training_bounds():
    train = pd.DataFrame({"sensor": [1.0, 2.0, 3.0, 4.0, 5.0]})
    first_validation = pd.DataFrame({"sensor": [6.0, 1000.0]})
    second_validation = pd.DataFrame({"sensor": [6.0, -1000.0]})

    first = FoldOutlierClipper("iqr", 1.5).fit(train)
    second = FoldOutlierClipper("iqr", 1.5).fit(train)

    assert first.lower_bounds_.equals(second.lower_bounds_)
    assert first.upper_bounds_.equals(second.upper_bounds_)
    assert first.outlier_flags(first_validation).tolist() == [False, True]
    assert second.outlier_flags(second_validation).tolist() == [False, True]
    assert first.transform(first_validation).iloc[1, 0] == first.upper_bounds_["sensor"]


def test_holdout_flags_but_keeps_all_validation_outliers(config_factory):
    timestamps = pd.date_range("2025-01-01", periods=20, freq="h")
    sensor = np.arange(20, dtype=float)
    sensor[-4:] = [1000.0, 1100.0, 1200.0, 1300.0]
    frame = pd.DataFrame({
        "timestamp": timestamps,
        "reference_pm25": np.arange(20, dtype=float) * 2,
        "sensor_pm25": sensor,
    })
    training = config_factory(["ridge"], validation_method="holdout", test_size=0.2)["training"]

    result = train_models(
        frame,
        "reference_pm25",
        "timestamp",
        training,
        outlier_method="iqr",
        outlier_threshold=1.5,
    )[0]

    assert len(result.validation_predictions) == 4
    assert result.validation_predictions["outlier_flag"].all()
    assert np.isfinite(result.metrics["rmse"])
    clipper = fitted_outlier_clipper(result.model)
    assert clipper is not None
    assert clipper.upper_bounds_["sensor_pm25"] < sensor[-1]

    changed_test = frame.copy()
    changed_test.loc[16:, "sensor_pm25"] = -1_000_000.0
    changed_result = train_models(
        changed_test,
        "reference_pm25",
        "timestamp",
        training,
        outlier_method="iqr",
        outlier_threshold=1.5,
    )[0]
    changed_clipper = fitted_outlier_clipper(changed_result.model)
    assert changed_clipper.lower_bounds_.equals(clipper.lower_bounds_)
    assert changed_clipper.upper_bounds_.equals(clipper.upper_bounds_)


def test_negative_feature_lags_are_rejected():
    frame = pd.DataFrame({"sensor": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="negative lags use future observations"):
        create_lag_features(frame, ["sensor"], [-1])
