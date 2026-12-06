"""Fold-fitted predictor preprocessing used during model validation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class FoldOutlierClipper(BaseEstimator, TransformerMixin):
    """Fit outlier bounds on a training fold and clip both train and test rows.

    Validation observations are never removed. Outlier flags can be queried
    before clipping so evaluation can retain and report those observations.
    """

    def __init__(self, method: str = "none", threshold: float = 1.5) -> None:
        self.method = method
        self.threshold = threshold

    def fit(self, X: Any, y: Any = None) -> "FoldOutlierClipper":
        frame = self._frame(X)
        method = "".join(
            character for character in str(self.method).strip().lower()
            if character.isalnum()
        )
        if method not in {"none", "iqr", "zscore"}:
            raise ValueError("Outlier method must be None, IQR, or Z-score.")
        if not np.isfinite(float(self.threshold)) or float(self.threshold) <= 0:
            raise ValueError("Outlier threshold must be a positive finite number.")

        self.method_ = method
        self.feature_names_in_ = frame.columns.to_numpy(dtype=object)
        self.lower_bounds_ = pd.Series(-np.inf, index=frame.columns, dtype=float)
        self.upper_bounds_ = pd.Series(np.inf, index=frame.columns, dtype=float)

        if method == "iqr":
            q1 = frame.quantile(0.25)
            q3 = frame.quantile(0.75)
            spread = q3 - q1
            self.lower_bounds_ = q1 - float(self.threshold) * spread
            self.upper_bounds_ = q3 + float(self.threshold) * spread
        elif method == "zscore":
            mean = frame.mean()
            std = frame.std(ddof=0).replace(0, 0.0)
            self.lower_bounds_ = mean - float(self.threshold) * std
            self.upper_bounds_ = mean + float(self.threshold) * std

        self.n_features_in_ = frame.shape[1]
        return self

    def outlier_flags(self, X: Any) -> pd.Series:
        frame = self._frame(X)
        if not hasattr(self, "lower_bounds_"):
            raise ValueError("FoldOutlierClipper must be fitted before flagging rows.")
        if list(frame.columns) != list(self.feature_names_in_):
            frame = frame.loc[:, list(self.feature_names_in_)]
        if self.method_ == "none":
            return pd.Series(False, index=frame.index, name="outlier_flag")
        outside = frame.lt(self.lower_bounds_) | frame.gt(self.upper_bounds_)
        return outside.fillna(False).any(axis=1).rename("outlier_flag")

    def transform(self, X: Any) -> pd.DataFrame:
        frame = self._frame(X)
        if not hasattr(self, "lower_bounds_"):
            raise ValueError("FoldOutlierClipper must be fitted before transforming.")
        if list(frame.columns) != list(self.feature_names_in_):
            missing = [c for c in self.feature_names_in_ if c not in frame.columns]
            if missing:
                raise ValueError("Missing fitted predictor column(s): " + ", ".join(missing))
            frame = frame.loc[:, list(self.feature_names_in_)]
        return frame.clip(lower=self.lower_bounds_, upper=self.upper_bounds_, axis="columns")

    @staticmethod
    def _frame(X: Any) -> pd.DataFrame:
        frame = pd.DataFrame(X).copy()
        if frame.empty and frame.shape[1] == 0:
            raise ValueError("Outlier preprocessing requires at least one predictor.")
        for column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        return frame
