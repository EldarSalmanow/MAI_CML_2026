from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from src.metrics import mae, mape, mse, r2


class KFold:
    """Разбиение данных на K фолдов (аналог sklearn.model_selection.KFold)."""

    def __init__(
        self,
        n_splits: int = 5,
        shuffle: bool = True,
        random_state: int | None = 42,
    ) -> None:
        if n_splits < 2:
            raise ValueError(f"n_splits должен быть >= 2, получено {n_splits}")
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X: ArrayLike) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Генерирует пары индексов (train_idx, val_idx) для каждого фолда."""
        n_samples = len(X)
        if self.n_splits > n_samples:
            raise ValueError(
                f"n_splits ({self.n_splits}) не может превышать число объектов ({n_samples})."
            )

        indices = np.arange(n_samples)
        if self.shuffle:
            rng = np.random.default_rng(self.random_state)
            rng.shuffle(indices)

        # Точное распределение размеров фолдов (если n_samples не делится нацело)
        fold_sizes = np.full(self.n_splits, n_samples // self.n_splits, dtype=int)
        fold_sizes[: n_samples % self.n_splits] += 1

        current = 0
        for fold_size in fold_sizes:
            start, stop = current, current + fold_size
            val_idx = indices[start:stop]
            train_idx = np.concatenate([indices[:start], indices[stop:]])
            yield train_idx, val_idx
            current = stop


class LeaveOneOut:
    """Кросс-валидация Leave-One-Out (каждый объект по очереди становится валидацией)."""

    def split(self, X: ArrayLike) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Генерирует пары индексов (train_idx, val_idx) длины n-1 и 1."""
        n_samples = len(X)
        if n_samples < 2:
            raise ValueError("Для LeaveOneOut нужно минимум 2 объекта.")

        indices = np.arange(n_samples)
        for i in range(n_samples):
            val_idx = np.array([i], dtype=int)
            train_idx = np.concatenate([indices[:i], indices[i + 1 :]])
            yield train_idx, val_idx


def cross_val_evaluate(
    X: ArrayLike,
    y: ArrayLike,
    splitter: KFold | LeaveOneOut,
    model_factory: Callable[[], Any],
    scaler_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Проводит честную кросс-валидацию без утечки данных и считает OOF-метрики."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64).ravel()

    oof_preds = np.zeros(len(y_arr), dtype=np.float64)
    fold_mses: list[float] = []
    fold_maes: list[float] = []

    for train_idx, val_idx in splitter.split(X_arr):
        X_tr, y_tr = X_arr[train_idx], y_arr[train_idx]
        X_va, y_va = X_arr[val_idx], y_arr[val_idx]

        # Защита от Data Leakage: скейлер обучается ТОЛЬКО на train_idx!
        if scaler_factory is not None:
            scaler = scaler_factory()
            X_tr = scaler.fit_transform(X_tr)
            X_va = scaler.transform(X_va)

        model = model_factory()
        model.fit(X_tr, y_tr)
        preds = model.predict(X_va)

        oof_preds[val_idx] = preds
        fold_mses.append(mse(y_va, preds))
        fold_maes.append(mae(y_va, preds))

    return {
        "oof_preds": oof_preds,
        "oof_mse": mse(y_arr, oof_preds),
        "oof_mae": mae(y_arr, oof_preds),
        "oof_r2": r2(y_arr, oof_preds),
        "oof_mape": mape(y_arr, oof_preds),
        "fold_mse_mean": float(np.mean(fold_mses)),
        "fold_mse_std": float(np.std(fold_mses)),
    }


def cross_val_evaluate_df(
    df: pd.DataFrame,
    target_col: str,
    splitter: KFold | LeaveOneOut,
    fe_factory: Callable[[], Any],
    model_factory: Callable[[], Any],
    scaler_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Честная CV для DataFrame: FeatureEngineer и Scaler обучаются строго внутри каждого фолда."""
    y_arr = df[target_col].to_numpy(dtype=np.float64)
    oof_preds = np.zeros(len(df), dtype=np.float64)
    fold_mses: list[float] = []

    for train_idx, val_idx in splitter.split(df):
        df_tr = df.iloc[train_idx]
        df_va = df.iloc[val_idx]
        y_tr, y_va = y_arr[train_idx], y_arr[val_idx]

        fe = fe_factory()
        X_tr = fe.fit_transform(df_tr)
        X_va = fe.transform(df_va)

        if scaler_factory is not None:
            scaler = scaler_factory()
            X_tr = scaler.fit_transform(X_tr)
            X_va = scaler.transform(X_va)

        model = model_factory()
        model.fit(X_tr, y_tr)
        preds = model.predict(X_va)

        oof_preds[val_idx] = preds
        fold_mses.append(mse(y_va, preds))

    return {
        "oof_preds": oof_preds,
        "oof_mse": mse(y_arr, oof_preds),
        "oof_mae": mae(y_arr, oof_preds),
        "oof_r2": r2(y_arr, oof_preds),
        "oof_mape": mape(y_arr, oof_preds),
        "fold_mse_mean": float(np.mean(fold_mses)),
        "fold_mse_std": float(np.std(fold_mses)),
    }
