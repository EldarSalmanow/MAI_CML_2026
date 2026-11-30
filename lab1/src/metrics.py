from typing import Callable
import numpy as np


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Вычисляет Mean Squared Error (MSE)."""
    return float(np.mean((y_true - y_pred) ** 2))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Вычисляет Mean Absolute Error (MAE)."""
    return float(np.mean(np.abs(y_true - y_pred)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Вычисляет коэффициент детерминации R^2."""
    if len(y_true) < 2:
        return np.nan
    total = np.sum((y_true - y_true.mean()) ** 2)
    if total == 0:
        return float(np.array_equal(y_true, y_pred))
    return float(1 - np.sum((y_true - y_pred) ** 2) / total)


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """Вычисляет Mean Absolute Percentage Error (MAPE)."""
    return float(np.mean(np.abs(y_true - y_pred) / np.maximum(np.abs(y_true), eps)))


def regression_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Вычисляет четыре метрики ЛР для одного набора прогнозов."""
    return {
        "MSE": mse(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
    }


def test_metric_against_sklearn(
    custom_metric: Callable[[np.ndarray, np.ndarray], float],
    sklearn_metric: Callable[[np.ndarray, np.ndarray], float],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    atol: float = 1e-6
) -> None:
    """Сравнивает пользовательскую метрику с эталонной из sklearn (через assert)."""
    np.testing.assert_allclose(custom_metric(y_true, y_pred),
                               sklearn_metric(y_true, y_pred), atol=atol, rtol=0)
