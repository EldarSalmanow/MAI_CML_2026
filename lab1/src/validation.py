from abc import ABC, abstractmethod
from typing import Callable, Iterator, Optional, Union

import numpy as np
import pandas as pd

from .features import BaseTransformer
from .linear_regression import LinearRegression


class BaseCrossValidator(ABC):
    """Базовый интерфейс для стратегий кросс-валидации."""

    @abstractmethod
    def split(self, X: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Генерирует пары индексов (train_indices, val_indices) для каждого фолда."""
        pass


class KFold(BaseCrossValidator):
    """Разбиение выборки на k непересекающихся фолдов."""

    def __init__(
        self,
        n_splits: int = 5,
        shuffle: bool = True,
        random_state: Optional[int] = None
    ) -> None:
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        if not 2 <= self.n_splits <= len(X):
            raise ValueError("n_splits должно быть от 2 до числа объектов")
        indices = np.arange(len(X))
        if self.shuffle:
            np.random.default_rng(self.random_state).shuffle(indices)
        folds = np.array_split(indices, self.n_splits)
        for i, val in enumerate(folds):
            yield np.concatenate(folds[:i] + folds[i + 1:]), val


class LeaveOneOut(BaseCrossValidator):
    """Стратегия Leave-One-Out (LOO): в валидацию попадает ровно один объект."""

    def split(self, X: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        indices = np.arange(len(X))
        for i in indices:
            yield indices[indices != i], indices[i:i + 1]


def cross_validate(
    model_factory: Callable[[], "LinearRegression"],
    X: Union[pd.DataFrame, np.ndarray],
    y: np.ndarray,
    cv: BaseCrossValidator,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    feature_pipeline_factory: Optional[Callable[[], BaseTransformer]] = None
) -> list[float]:
    """
    На каждом фолде:
    1. Создаёт чистый feature_pipeline через фабрику (если передана).
    2. Обучает pipeline на (X_train, y_train) и трансформирует X_train, X_val.
    3. Обучает модель и оценивает метрику на X_val.
    """
    y = np.asarray(y)
    return [
        metric_fn(y[val], predictions)
        for val, predictions in _fold_predictions(model_factory, X, y, cv, feature_pipeline_factory)
    ]


def out_of_fold_predictions(model_factory, X, y, cv, feature_pipeline_factory=None) -> np.ndarray:
    """Собирает прогнозы KFold или LeaveOneOut в исходном порядке строк."""
    y = np.asarray(y)
    predictions = np.empty(len(y), dtype=float)
    for val, fold_predictions in _fold_predictions(model_factory, X, y, cv, feature_pipeline_factory):
        predictions[val] = fold_predictions
    return predictions


def _fold_predictions(model_factory, X, y, cv, feature_pipeline_factory):
    rows = X.iloc if isinstance(X, pd.DataFrame) else X
    for train, val in cv.split(X):
        X_train, X_val = rows[train], rows[val]
        if feature_pipeline_factory is not None:
            pipeline = feature_pipeline_factory()
            X_train = pipeline.fit_transform(X_train, y[train])
            X_val = pipeline.transform(X_val)
        model = model_factory().fit(X_train, y[train])
        yield val, model.predict(X_val)
