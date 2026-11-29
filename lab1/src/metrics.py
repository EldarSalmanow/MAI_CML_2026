import numpy as np
from sklearn import metrics as sk


def mse(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean((y_true - y_pred) ** 2))


def mae(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def r2_score(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / ss_tot)


def mape(y_true, y_pred, eps=1e-10):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred) / np.maximum(np.abs(y_true), eps)))


METRICS = {"MSE": mse, "MAE": mae, "R^2": r2_score, "MAPE": mape}


def compare_metrics_with_sklearn(y_true, y_pred):
    sk_metrics = {
        "MSE": sk.mean_squared_error,
        "MAE": sk.mean_absolute_error,
        "R^2": sk.r2_score,
        "MAPE": sk.mean_absolute_percentage_error,
    }
    res = {}
    for name, func in METRICS.items():
        val = func(y_true, y_pred)
        ref = float(sk_metrics[name](y_true, y_pred))
        res[name] = {"NumPy": val, "sklearn": ref, "Совпадают": bool(np.isclose(val, ref))}
    return res

# from typing import Callable
#
# import numpy as np
# from numpy.typing import ArrayLike
#
# MetricFn = Callable[[ArrayLike, ArrayLike], float]
#
#
# def mse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
#     y_true = np.asarray(y_true, dtype=float).ravel()
#     y_pred = np.asarray(y_pred, dtype=float).reshape(y_true.shape)
#
#     return float(np.mean((y_true - y_pred) ** 2))
#
#
# def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
#     y_true = np.asarray(y_true, dtype=float).ravel()
#     y_pred = np.asarray(y_pred, dtype=float).reshape(y_true.shape)
#
#     return float(np.mean(np.abs(y_true - y_pred)))
#
#
# def r2_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
#     y_true = np.asarray(y_true, dtype=float).ravel()
#     y_pred = np.asarray(y_pred, dtype=float).reshape(y_true.shape)
#
#     if y_true.size < 2:
#         return float("nan")
#
#     if np.all(y_true == y_true[0]):
#         return float(np.array_equal(y_true, y_pred))
#
#     squared_error = np.sum((y_true - y_pred) ** 2)
#     total_variation = np.sum((y_true - y_true.mean()) ** 2)
#
#     return float(1 - squared_error / total_variation)
#
#
# def mape(y_true: ArrayLike, y_pred: ArrayLike, eps: float = np.finfo(np.float64).eps) -> float:
#     y_true = np.asarray(y_true, dtype=float).ravel()
#     y_pred = np.asarray(y_pred, dtype=float).reshape(y_true.shape)
#
#     return float(np.mean(np.abs(y_true - y_pred) / np.maximum(np.abs(y_true), eps)))
#
#
# METRICS: dict[str, MetricFn] = {"MSE": mse, "MAE": mae, "R^2": r2_score, "MAPE": mape}
#
#
# def compare_metrics_with_sklearn(
#     y_true: ArrayLike, y_pred: ArrayLike, atol: float = 1e-8,
# ) -> dict[str, dict[str, float | bool]]:
#     from sklearn import metrics as sk
#
#     references = dict(zip(METRICS, (
#         sk.mean_squared_error, sk.mean_absolute_error, sk.r2_score, sk.mean_absolute_percentage_error,
#     )))
#     comparison = {}
#     for name, metric in METRICS.items():
#         score = metric(y_true, y_pred)
#         expected = float(references[name](y_true, y_pred))
#         comparison[name] = {
#             "NumPy": score, "sklearn": expected,
#             "Совпадают": bool(np.isclose(score, expected, atol=atol, equal_nan=True)),
#         }
#     return comparison
