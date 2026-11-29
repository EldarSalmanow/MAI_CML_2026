import numpy as np
import pandas as pd

from .config import SEED
from .preprocessing import target_vector


class KFold:
    def __init__(self, n_splits=5, shuffle=True, random_state=SEED):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X, groups=None):
        if groups is None:
            n = len(X)
            codes = np.arange(n)
        else:
            codes, unique = pd.factorize(groups, use_na_sentinel=False)
            n = len(unique)

        order = np.random.default_rng(self.random_state).permutation(n) if self.shuffle else np.arange(n)
        folds = np.array_split(order, self.n_splits)
        for i, val in enumerate(folds):
            train = np.concatenate(folds[:i] + folds[i + 1 :])
            if groups is not None:
                train = np.flatnonzero(np.isin(codes, train))
                val = np.flatnonzero(np.isin(codes, val))
            yield train, val


class LeaveOneOut:
    def split(self, X):
        rows = np.arange(len(X))
        for i in rows:
            yield rows[rows != i], rows[i : i + 1]


def cross_validate(X, y, folds, fit):
    X = X if isinstance(X, pd.DataFrame) else np.asarray(X)
    y = target_vector(y)
    preds = np.empty_like(y)
    for train_idx, val_idx in folds:
        predict = fit(X.take(train_idx, axis=0), y[train_idx])
        preds[val_idx] = np.asarray(predict(X.take(val_idx, axis=0))).ravel()
    return preds


def k_fold_cv(X, y, fit, k=5, random_state=SEED, groups=None):
    return cross_validate(X, y, KFold(k, random_state=random_state).split(X, groups), fit)


def leave_one_out_cv(X, y, fit):
    return cross_validate(X, y, LeaveOneOut().split(X), fit)

# """K-fold and leave-one-out validation with a fresh fit in each fold."""
#
# from collections.abc import Callable, Iterable, Iterator
# from dataclasses import dataclass
#
# import numpy as np
# from numpy.typing import ArrayLike
# from pandas import DataFrame, factorize
#
# from .config import SEED
# from .preprocessing import target_vector
#
# Features = DataFrame | ArrayLike
# Fold = tuple[np.ndarray, np.ndarray]
# FitPredictor = Callable[[Features, np.ndarray], Callable[[Features], ArrayLike]]
#
#
# @dataclass(frozen=True)
# class KFold:
#     n_splits: int = 5
#     shuffle: bool = True
#     random_state: int = SEED
#
#     def split(self, X: Features, groups: ArrayLike | None = None) -> Iterator[Fold]:
#         """Keep rows with the same group label in the same validation fold."""
#         codes = None
#         n_units = len(X)
#         if groups is not None:
#             labels = np.asarray(groups)
#             if labels.shape != (len(X),):
#                 raise ValueError("Supply one group label per row.")
#             codes, unique = factorize(labels, use_na_sentinel=False)
#             n_units = len(unique)
#         if not 2 <= self.n_splits <= n_units:
#             raise ValueError("n_splits must be between 2 and the number of rows or groups.")
#
#         indices = np.arange(n_units)
#         if self.shuffle:
#             indices = np.random.default_rng(self.random_state).permutation(n_units)
#         folds = np.array_split(indices, self.n_splits)
#         for i, validation in enumerate(folds):
#             training = np.concatenate(folds[:i] + folds[i + 1 :])
#             if n_units < len(X):
#                 training = np.flatnonzero(np.isin(codes, training))
#                 validation = np.flatnonzero(np.isin(codes, validation))
#             yield training, validation
#
#
# class LeaveOneOut:
#     def split(self, X: Features) -> Iterator[Fold]:
#         """Hold out one row at a time."""
#         if len(X) < 2:
#             raise ValueError("Leave-one-out needs at least two samples.")
#         rows = np.arange(len(X))
#         for i in rows:
#             yield rows[rows != i], rows[i : i + 1]
#
#
# def cross_validate(X: Features, y: ArrayLike, folds: Iterable[Fold], fit: FitPredictor) -> np.ndarray:
#     """Give fit only the training rows and place predictions in original row order."""
#     X = X if isinstance(X, DataFrame) else np.asarray(X)
#     y = target_vector(y)
#     if len(X) != len(y):
#         raise ValueError("X and y must have the same number of rows.")
#
#     predictions = np.empty_like(y)
#     seen = np.zeros(len(y), dtype=bool)
#     for training, validation in folds:
#         if np.intersect1d(training, validation).size:
#             raise ValueError("Training and validation rows must be disjoint.")
#         if seen[validation].any() or np.unique(validation).size != validation.size:
#             raise ValueError("Each row must be held out exactly once.")
#         predict = fit(X.take(training, axis=0), y[training])
#         predictions[validation] = np.asarray(predict(X.take(validation, axis=0))).reshape(validation.shape)
#         seen[validation] = True
#     if not seen.all():
#         raise ValueError("Each row must be held out exactly once.")
#     return predictions
#
#
# def k_fold_cv(
#     X: Features, y: ArrayLike, fit: FitPredictor, *, k: int = 5,
#     random_state: int = SEED, groups: ArrayLike | None = None,
# ) -> np.ndarray:
#     """Return aligned predictions from the held-out K-fold rows."""
#     return cross_validate(X, y, KFold(k, random_state=random_state).split(X, groups), fit)
#
#
# def leave_one_out_cv(X: Features, y: ArrayLike, fit: FitPredictor) -> np.ndarray:
#     """Return predictions from the individual held-out rows."""
#     return cross_validate(X, y, LeaveOneOut().split(X), fit)
