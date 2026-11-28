"""Numeric transformers fitted on training data and reused for inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, TransformerMixin

from .config import DEMO_COLUMNS, TARGET, ProjectConfig


def target_vector(y):
    """Accept a vector or a single-column matrix of targets."""
    values = np.asarray(y, dtype=np.float64)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1 or not len(values):
        raise ValueError("Supply a nonempty vector of targets.")
    return values


def regression_inputs(X, y):
    """Convert regression inputs and check that each row has one target."""
    features, target = np.asarray(X, dtype=float), target_vector(y)
    if len(features) != len(target):
        raise ValueError("X and y must contain the same number of samples.")
    return features, target


def center_columns(X):
    """Return centered columns and their means with a rounding correction."""
    mean = X.mean(axis=0)
    centered = X - mean
    correction = centered.mean(axis=0)
    return centered - correction, mean + correction


class ZScoreScaler(TransformerMixin, BaseEstimator):
    """Standardize each column using training mean and population variance."""

    def fit(self, X: ArrayLike, y=None) -> Self:
        """Store the training mean and scale, using scale 1 for constant columns."""
        centered, self.mean = center_columns(np.asarray(X, dtype=float))
        scale = np.sqrt(np.mean(np.square(centered), axis=0))
        self.scale = np.where(scale == 0, 1.0, scale)
        return self

    def transform(self, X: ArrayLike) -> np.ndarray:
        """Apply the stored training statistics."""
        return (np.asarray(X, dtype=float) - self.mean) / self.scale

class MinMaxScaler(TransformerMixin, BaseEstimator):
    """Map training extrema to 0 and 1 and extrapolate on new rows."""

    def fit(self, X: ArrayLike, y=None) -> Self:
        """Store training extrema, using a unit denominator for a zero range."""
        values = np.asarray(X, dtype=float)
        self.minimum = values.min(axis=0)
        span = values.max(axis=0) - self.minimum
        self.scale = np.where(span == 0, 1.0, span)
        return self

    def transform(self, X: ArrayLike) -> np.ndarray:
        """Apply the stored extrema without clipping validation or test values."""
        return (np.asarray(X, dtype=float) - self.minimum) / self.scale


class Imputer(TransformerMixin, BaseEstimator):
    """Replace NaN and infinity with per-column training statistics."""

    def __init__(self, strategy="median", fill_value=0.0):
        self.strategy = strategy
        self.fill_value = fill_value

    def fit(self, X: ArrayLike, y=None) -> Self:
        """Learn replacements from finite values, using fill_value for empty columns."""
        columns = np.asarray(X, dtype=float).T
        self.statistics = np.full(len(columns), self.fill_value, dtype=float)
        if self.strategy != "constant":
            reduce = np.mean if self.strategy == "mean" else np.median
            for i, column in enumerate(columns):
                observed = column[np.isfinite(column)]
                if observed.size:
                    self.statistics[i] = reduce(observed)
        return self

    def transform(self, X):
        """Fill nonfinite entries without dropping rows or columns."""
        values = np.asarray(X, dtype=float)
        return np.where(np.isfinite(values), values, self.statistics)


class OutlierWinsorizer(TransformerMixin, BaseEstimator):
    """Limit features to per-column training quantiles."""

    def __init__(self, lower_quantile=0.01, upper_quantile=0.99):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X: ArrayLike, y=None) -> Self:
        """Learn quantile limits from finite training values in each column."""
        columns = np.asarray(X, dtype=float).T
        self.lower = np.full(len(columns), -np.inf)
        self.upper = np.full(len(columns), np.inf)
        quantiles = [self.lower_quantile, self.upper_quantile]
        for i, column in enumerate(columns):
            observed = column[np.isfinite(column)]
            if observed.size:
                self.lower[i], self.upper[i] = np.quantile(observed, quantiles)
        return self

    def transform(self, X):
        """Clip finite values, preserving missing entries for a separate imputer."""
        values = np.asarray(X, dtype=float)
        return np.where(np.isfinite(values), np.clip(values, self.lower, self.upper), values)


@dataclass(frozen=True)
class DemoSplit:
    """Scaled training and holdout arrays for comparisons with sklearn."""
    X_train: np.ndarray
    X_val: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray


def compare_scalers_with_sklearn(
    train: pd.DataFrame, config: ProjectConfig = ProjectConfig(),
) -> tuple[DemoSplit, pd.DataFrame]:
    """Fit both custom scalers on the same subset and check held-out rows."""
    from sklearn.preprocessing import MinMaxScaler as SkMinMax
    from sklearn.preprocessing import StandardScaler

    X = train[list(DEMO_COLUMNS)].to_numpy()
    y = train[TARGET].to_numpy()
    rows = np.random.default_rng(config.seed).permutation(len(train))
    split = config.demo_train_size
    fit_rows, val_rows = rows[:split], rows[split:split + config.demo_validation_size]
    X_train, X_val = X[fit_rows], X[val_rows]
    standardizer = ZScoreScaler()
    comparisons = []
    for custom, reference in [(standardizer, StandardScaler()), (MinMaxScaler(), SkMinMax())]:
        actual = custom.fit(X_train).transform(X_val)
        expected = reference.fit(X_train).transform(X_val)
        np.testing.assert_allclose(actual, expected, atol=1e-10)
        comparisons.append((type(custom).__name__, float(np.max(np.abs(actual - expected)))))
    demo = DemoSplit(standardizer.transform(X_train), standardizer.transform(X_val),
                     y[fit_rows], y[val_rows])
    return demo, pd.DataFrame(comparisons, columns=["Скейлер", "Максимальное расхождение"])
