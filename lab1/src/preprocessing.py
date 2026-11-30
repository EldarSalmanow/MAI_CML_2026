from abc import abstractmethod
from typing import Optional
import numpy as np
import pandas as pd


from .features import BaseTransformer


class BaseScaler(BaseTransformer):
    """Базовый интерфейс для нормализаторов данных."""

    @abstractmethod
    def fit(self, X: np.ndarray, y=None) -> "BaseScaler":
        """Вычисляет параметры масштабирования по обучающей выборке."""
        pass

    @abstractmethod
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Применяет масштабирование к данным."""
        pass

    def fit_transform(self, X: np.ndarray, y=None) -> np.ndarray:
        """Обучает скейлер и сразу преобразует данные."""
        return self.fit(X, y).transform(X)


class StandardScaler(BaseScaler):
    """Z-score нормализация: (X - mean) / std."""

    def __init__(self) -> None:
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y=None) -> "StandardScaler":
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X) - self.mean_) / np.where(self.std_ == 0, 1, self.std_)


class MinMaxScaler(BaseScaler):
    """Min-Max нормализация в заданный диапазон [feature_range[0], feature_range[1]]."""

    def __init__(self, feature_range: tuple[float, float] = (0.0, 1.0)) -> None:
        self.feature_range = feature_range
        self.min_: Optional[np.ndarray] = None
        self.max_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y=None) -> "MinMaxScaler":
        X = np.asarray(X, dtype=float)
        self.min_ = X.min(axis=0)
        self.max_ = X.max(axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        low, high = self.feature_range
        span = self.max_ - self.min_
        return low + (high - low) * (np.asarray(X) - self.min_) / np.where(span == 0, 1, span)


class LoanFeatures(BaseTransformer):
    """Заполняет пропуски, строит финансовые признаки и кодирует категории."""

    def _prepare(self, X):
        frame = X.drop(columns="ID", errors="ignore").copy()
        if "ApplicationDate" in frame:
            date = pd.to_datetime(frame.pop("ApplicationDate"), errors="coerce")
            frame["ApplicationMonth"] = date.dt.month
        return frame.replace([np.inf, -np.inf], np.nan)

    def _encode(self, frame):
        frame = frame.fillna(self.medians_)
        # Группы кредитного рейтинга и дохода из первой версии ЛР.
        for col, cuts in {"CreditScore": [600, 650, 700, 750],
                          "AnnualIncome": [30000, 50000, 80000, 120000],
                          "DebtToIncomeRatio": [0.2, 0.3, 0.4, 0.5],
                          "NetWorth": [50000, 100000, 250000, 500000]}.items():
            if col in frame:
                frame[col + "Group"] = np.searchsorted(cuts, frame[col], side="right")

        # Упрощённый финансовый индекс из lab1. Коэффициенты заданы вручную.
        fields = {"CreditScore", "MonthlyIncome", "TotalDebtToIncomeRatio", "LoanAmount",
                  "InterestRate", "BankruptcyHistory", "NetWorth"}
        if fields.issubset(frame):
            margin = (
                frame["CreditScore"] / 250 - 12 * frame["MonthlyIncome"] / 100000
                + 2 * frame["TotalDebtToIncomeRatio"] + frame["LoanAmount"] / 90000
                + 10 * frame["InterestRate"] + 0.5 * frame["BankruptcyHistory"]
                - frame["NetWorth"] / 500000 - 4.35
            )
            frame["FinancialIndex"] = 1 / (1 + np.exp((3 * margin).clip(-50, 50)))
        return pd.get_dummies(frame, dummy_na=True)

    def fit(self, X, y=None):
        frame = self._prepare(X)
        self.medians_ = frame.select_dtypes("number").median().fillna(0)
        self.columns_ = self._encode(frame).columns
        return self

    def transform(self, X):
        encoded = self._encode(self._prepare(X))
        return encoded.reindex(columns=self.columns_, fill_value=0).to_numpy(dtype=float)


def prepare_train(train_df: pd.DataFrame, target_col: str = "RiskScore") -> pd.DataFrame:
    """Оставляет уникальные строки с корректной меткой."""
    train = train_df.dropna(subset=[target_col]).drop_duplicates()
    if target_col == "RiskScore":
        train = train[train[target_col].between(0, 100)]
    return train.reset_index(drop=True)


def preprocess_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str = "RiskScore"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Выполняет базовую очистку, обработку пропусков, кодирование категорий
    и генерацию новых признаков (feature engineering) без утечки данных из test.
    Возвращает (X_train, y_train, X_test).
    """
    train = prepare_train(train_df, target_col)
    features = LoanFeatures()
    X_train = features.fit_transform(train.drop(columns=target_col))
    return X_train, train[target_col].to_numpy(), features.transform(test_df)
