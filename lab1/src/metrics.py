from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)


def _to_1d_float_array(arr: ArrayLike) -> np.ndarray:
    """Преобразует входные данные в одномерный numpy-массив типа float64."""
    return np.asarray(arr, dtype=np.float64).ravel()


def mse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean Squared Error (среднеквадратичная ошибка)."""
    y_t = _to_1d_float_array(y_true)
    y_p = _to_1d_float_array(y_pred)
    return float(np.mean((y_t - y_p) ** 2))


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean Absolute Error (средняя абсолютная ошибка)."""
    y_t = _to_1d_float_array(y_true)
    y_p = _to_1d_float_array(y_pred)
    return float(np.mean(np.abs(y_t - y_p)))


def r2(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Коэффициент детерминации R^2."""
    y_t = _to_1d_float_array(y_true)
    y_p = _to_1d_float_array(y_pred)

    ss_res = np.sum((y_t - y_p) ** 2)
    ss_tot = np.sum((y_t - np.mean(y_t)) ** 2)

    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return float(1.0 - ss_res / ss_tot)


def mape(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean Absolute Percentage Error (в долях, аналогично sklearn)."""
    y_t = _to_1d_float_array(y_true)
    y_p = _to_1d_float_array(y_pred)

    eps = np.finfo(np.float64).eps
    denominator = np.maximum(np.abs(y_t), eps)
    return float(np.mean(np.abs(y_t - y_p) / denominator))


def compare_metrics_with_sklearn(y_true: ArrayLike, y_pred: ArrayLike) -> pd.DataFrame:
    """Сравнивает наши реализации всех 4 метрик с эталонами из sklearn."""
    rows = [
        ("MSE", mse(y_true, y_pred), float(mean_squared_error(y_true, y_pred))),
        ("MAE", mae(y_true, y_pred), float(mean_absolute_error(y_true, y_pred))),
        ("R2", r2(y_true, y_pred), float(r2_score(y_true, y_pred))),
        ("MAPE", mape(y_true, y_pred), float(mean_absolute_percentage_error(y_true, y_pred))),
    ]
    df = pd.DataFrame(rows, columns=["Metric", "Custom", "Sklearn"])
    df["Abs_Diff"] = (df["Custom"] - df["Sklearn"]).abs()
    return df
