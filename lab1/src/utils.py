import numpy as np
import pandas as pd
from sklearn import linear_model, metrics

from .linear_regression import LinearRegression
from .metrics import mae, mape, mse, r2_score, regression_scores, test_metric_against_sklearn


def compare_models(
    custom_model: LinearRegression,
    sklearn_model: object,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray
) -> pd.DataFrame:
    """
    Обучает пользовательскую модель и модель из sklearn на одних данных,
    возвращает сводную таблицу с метриками (MSE, MAE, R2, MAPE) и разницей весов.
    """
    custom_model.fit(X_train, y_train)
    sklearn_model.fit(X_train, y_train)
    rows = {}
    for name, model, weights in [("custom", custom_model, custom_model.weights_),
                                 ("sklearn", sklearn_model, sklearn_model.coef_)]:
        pred = model.predict(X_val)
        rows[name] = regression_scores(y_val, pred)
        rows[name]["weight_diff_l2"] = np.linalg.norm(weights - sklearn_model.coef_)
    return pd.DataFrame.from_dict(rows, orient="index")


def compare_solvers(models, X_train, y_train, X_val, y_val) -> pd.DataFrame:
    """Обучает переданные модели и сводит сравнения со sklearn в одну таблицу."""
    rows = {}
    for model in models:
        if model.solver == "sgd":
            reference = linear_model.SGDRegressor(penalty=None, random_state=model.random_state)
        else:
            reference = linear_model.LinearRegression()
        scores = compare_models(model, reference, X_train, y_train, X_val, y_val)
        rows[model.solver] = {
            "MSE своя": scores.loc["custom", "MSE"],
            "MSE sklearn": scores.loc["sklearn", "MSE"],
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def compare_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """Проверяет метрики ЛР на тех же прогнозах, что и sklearn."""
    pairs = {
        "MSE": (mse, metrics.mean_squared_error),
        "MAE": (mae, metrics.mean_absolute_error),
        "R2": (r2_score, metrics.r2_score),
        "MAPE": (mape, metrics.mean_absolute_percentage_error),
    }
    rows = {}
    for name, (metric, reference) in pairs.items():
        test_metric_against_sklearn(metric, reference, y_true, y_pred)
        rows[name] = {"Своя": metric(y_true, y_pred), "sklearn": reference(y_true, y_pred)}
    return pd.DataFrame.from_dict(rows, orient="index")


def make_submission(
    model: LinearRegression,
    X_test: np.ndarray,
    test_ids: pd.Series,
    output_path: str = "submission.csv"
) -> pd.DataFrame:
    """Формирует предсказания на тесте и сохраняет файл для отправки на Kaggle."""
    submission = pd.DataFrame({"ID": np.asarray(test_ids), "RiskScore": model.predict(X_test)})
    submission.to_csv(output_path, index=False)
    return submission
