from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike


class ZScoreScaler:
    """Z-score нормализация (стандартизация): (X - mean) / std."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: ArrayLike) -> ZScoreScaler:
        X_arr = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(X_arr, axis=0)
        std = np.std(X_arr, axis=0, ddof=0)
        # Защита от константных столбцов (где std == 0), как в sklearn
        self.scale_ = np.where(std == 0.0, 1.0, std)
        return self

    def transform(self, X: ArrayLike) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Сначала нужно вызвать fit() на обучающих данных!")
        X_arr = np.asarray(X, dtype=np.float64)
        return (X_arr - self.mean_) / self.scale_

    def fit_transform(self, X: ArrayLike) -> np.ndarray:
        return self.fit(X).transform(X)


class MinMaxScaler:
    """Min-Max нормализация: (X - min) / (max - min) в диапазон [0, 1]."""

    def __init__(self) -> None:
        self.min_: np.ndarray | None = None
        self.max_: np.ndarray | None = None
        self.scale_range_: np.ndarray | None = None

    def fit(self, X: ArrayLike) -> MinMaxScaler:
        X_arr = np.asarray(X, dtype=np.float64)
        self.min_ = np.min(X_arr, axis=0)
        self.max_ = np.max(X_arr, axis=0)
        data_range = self.max_ - self.min_
        # Защита от константных столбцов (где max == min)
        self.scale_range_ = np.where(data_range == 0.0, 1.0, data_range)
        return self

    def transform(self, X: ArrayLike) -> np.ndarray:
        if self.min_ is None or self.scale_range_ is None:
            raise RuntimeError("Сначала нужно вызвать fit() на обучающих данных!")
        X_arr = np.asarray(X, dtype=np.float64)
        return (X_arr - self.min_) / self.scale_range_

    def fit_transform(self, X: ArrayLike) -> np.ndarray:
        return self.fit(X).transform(X)


def inspect_and_clean_train(
    train_df: pd.DataFrame,
    target_col: str,
    min_target: float = 0.0,
    max_target: float = 100.0,
    drop_duplicates: bool = True,
) -> pd.DataFrame:
    """Очищает train от пустых строк, выбросов таргета вне [min_target, max_target] и дубликатов."""
    df = train_df.copy()
    initial_len = len(df)

    # 1. Удаляем строки без таргета (полностью пустые строки)
    df = df.dropna(subset=[target_col])
    after_na_len = len(df)

    # 2. Смотрим, какие значения таргета выпадают за разумный диапазон
    outliers_mask = (df[target_col] < min_target) | (df[target_col] > max_target)
    n_outliers = int(outliers_mask.sum())
    if n_outliers > 0:
        print(f"Найдено выбросов {target_col} вне [{min_target}, {max_target}]: {n_outliers}")
        print("Примеры значений выбросов:", df.loc[outliers_mask, target_col].value_counts().head(10).to_dict())
        df = df.loc[~outliers_mask]

    # 3. Проверяем и удаляем полные дубликаты
    n_dups = int(df.duplicated().sum())
    if drop_duplicates and n_dups > 0:
        df = df.drop_duplicates()

    df = df.reset_index(drop=True)
    print(
        f"Очистка завершена: {initial_len} -> без NaN таргета: {after_na_len} "
        f"-> без выбросов таргета: {after_na_len - n_outliers} "
        f"-> без дубликатов (было {n_dups}): {len(df)}"
    )
    return df
