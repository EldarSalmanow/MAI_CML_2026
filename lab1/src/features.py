from abc import ABC, abstractmethod
from typing import Optional, Sequence, Union
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtr

from .linear_regression import LinearRegression


class BaseTransformer(ABC):
    """
    Единый базовый интерфейс для всех шагов обработки:
    очистки, генерации признаков, отбора признаков и скейлинга.
    """

    @abstractmethod
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Optional[np.ndarray] = None
    ) -> "BaseTransformer":
        """Запоминает статистики/параметры преобразования по обучающим данным."""
        pass

    @abstractmethod
    def transform(
        self,
        X: Union[pd.DataFrame, np.ndarray]
    ) -> Union[pd.DataFrame, np.ndarray]:
        """Применяет преобразование к данным."""
        pass

    def fit_transform(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Optional[np.ndarray] = None
    ) -> Union[pd.DataFrame, np.ndarray]:
        """Вызывает fit, затем transform."""
        return self.fit(X, y).transform(X)


class FeaturePipeline(BaseTransformer):
    """
    Последовательно применяет список трансформеров (Imputer -> Encoder ->
    OutlierClipper -> DomainFeatureGenerator -> Selector -> Scaler).
    Позволяет передавать весь препроцессинг и FE как единый объект в cross_validate.
    """

    def __init__(self, steps: Sequence[tuple[str, BaseTransformer]]) -> None:
        self.steps = steps

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Optional[np.ndarray] = None
    ) -> "FeaturePipeline":
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        for _, step in self.steps:
            X = step.fit_transform(X, y)
        return X

    def transform(
        self,
        X: Union[pd.DataFrame, np.ndarray]
    ) -> Union[pd.DataFrame, np.ndarray]:
        for _, step in self.steps:
            X = step.transform(X)
        return X


# Границы групп из первой версии лабораторной.
BANDS = {
    "CreditScore": [600, 650, 700, 750],
    "AnnualIncome": [30_000, 50_000, 80_000, 120_000],
    "DebtToIncomeRatio": [.2, .3, .4, .5],
    "NetWorth": [50_000, 100_000, 250_000, 500_000],
    "LengthOfCreditHistory": [3, 5, 7, 10],
    "CreditCardUtilizationRate": [.2, .4, .6, .8],
}


def risk_features(x):
    """Интервальные признаки и плавный переход между двумя уровнями риска."""
    date = pd.to_datetime(x.ApplicationDate).dt
    education = x.EducationLevel.map({"High School": .2, "Associate": .1, "Bachelor": 0,
                                      "Master": -.1, "Doctorate": -.2}).fillna(0)
    equity = (x.TotalAssets - x.TotalLiabilities).clip(lower=1000)
    margin = (
        (x.CreditScore - 600) / 250 - 12 * x.MonthlyIncome / 100_000
        + 2 * (x.TotalDebtToIncomeRatio - .4) + (x.LoanAmount - 10_000) / 90_000
        + 10 * (x.InterestRate - .05) + .5 * x.BankruptcyHistory + .3 * x.PreviousLoanDefaults
        - x.PaymentHistory / 120 - x.LengthOfCreditHistory / 60 - equity / 500_000
        + .2 * (x.EmploymentStatus == "Unemployed") - .1 * x.HomeOwnershipStatus.isin(["Own", "Mortgage"])
        + (x.Age - 40).abs() / 100 - x.Experience / 200 + education - .1 * date.month.between(3, 8)
    )
    adjustment = (.1 * (x.SavingsAccountBalance / 10_000).clip(upper=5)
                  - .45 * (x.CreditCardUtilizationRate - .3) + .009 * (x.Age - 50).clip(lower=0))
    t = (ndtr(-margin / .52) + ndtr(-(margin + adjustment) / .52)) / 2
    near = np.exp(-.5 * ((margin + adjustment / 2) / .52) ** 2)

    basis = pd.DataFrame({col: np.searchsorted(cuts, x[col], side="right")
                          for col, cuts in BANDS.items()}, index=x.index)
    basis["bankruptcy"] = x.BankruptcyHistory
    basis["default"] = x.PreviousLoanDefaults
    basis["employed"] = (x.EmploymentStatus == "Employed").astype(float)
    points = basis.to_numpy() @ [-4, -2, 2, -2, -1, 1.2, 12, 2.5, -3]
    basis["transition"] = t
    basis["transition_points"] = t * points
    basis["early_shift"] = near * (date.year < 1985)
    basis["adjustment"] = near * adjustment
    basis["width"] = near * margin
    lines = (x.NumberOfOpenCreditLines - 3).clip(-3, 4)
    tenure = (x.JobTenure - 5).clip(-4, 5)
    payments = (x.PaymentHistory - 24).clip(-8, 8)
    basis["local_lines"] = near * lines
    basis["local_tenure"] = near * tenure
    basis["local_payments"] = near * payments
    basis["local_history"] = near * lines * payments
    basis["local_capital"] = near * tenure * np.log1p(x.NetWorth / 50_000).clip(upper=4)
    # Соседние пороги могут давать разную прибавку к риску внутри одной шкалы.
    for col, cuts in BANDS.items():
        for cut in cuts:
            basis[f"step_{col}_{cut}"] = (x[col] >= cut).astype(float)
    return basis


class RiskFeatures(BaseTransformer):
    """Для неполной заявки усредняет признаки по возможным значениям пропусков."""

    def fit(self, X, y=None):
        complete = X.dropna(subset=["CreditScore", "BaseInterestRate", "TotalAssets", "BankruptcyHistory"])
        self.medians_ = X.select_dtypes("number").median()
        # В данных базовая ставка линейно зависит от рейтинга, срока и суммы кредита.
        cols = ["CreditScore", "LoanDuration", "LoanAmount"]
        self.rate_model_ = LinearRegression().fit(complete[cols], complete.BaseInterestRate)
        self.rate_std_ = (complete.InterestRate / complete.BaseInterestRate).std()
        self.income_cuts_ = np.unique(complete.MonthlyIncome.quantile(np.arange(.1, 1, .1)))
        group = np.searchsorted(self.income_cuts_, complete.MonthlyIncome)
        self.prior_ = np.zeros((len(self.income_cuts_) + 1, 551))
        np.add.at(self.prior_, (group, complete.CreditScore.astype(int) - 300), 1)
        # Сглаживаем частоты соседних рейтингов, сохраняя пики на 300 и 850.
        self.prior_[:, 1:-1] = gaussian_filter1d(self.prior_[:, 1:-1], 8, axis=1)
        self.prior_ += .01
        q = (np.arange(128) + .5) / 128
        self.asset_draws_ = (complete.TotalAssets - complete.SavingsAccountBalance).quantile(q).to_numpy()
        rng = np.random.default_rng(42)
        self.bankruptcy_draws_ = rng.permutation(q) < complete.BankruptcyHistory.mean()
        self.credit_quantiles_ = rng.permutation(q)
        return self

    def _credit_draws(self, x):
        grid = np.arange(300, 851)
        credit, duration, amount = self.rate_model_.weights_
        base = (self.rate_model_.bias_ + duration * x.LoanDuration + amount * x.LoanAmount).to_numpy()[:, None]
        base = base + credit * grid
        ratio = x.InterestRate.to_numpy()[:, None] / base
        prior = self.prior_[np.searchsorted(self.income_cuts_, x.MonthlyIncome)]
        prob = prior * np.exp(-.5 * ((ratio - 1) / self.rate_std_) ** 2) / base
        limit = np.isclose(ratio, .8, atol=1e-9, rtol=0) | np.isclose(ratio, 1.2, atol=1e-9, rtol=0)
        prob *= np.where(limit.any(axis=1, keepdims=True), limit, (ratio >= .8) & (ratio <= 1.2))
        cdf = np.where(prob.sum(axis=1, keepdims=True) > 0, prob, prior).cumsum(axis=1)
        return np.array([grid[np.searchsorted(row, self.credit_quantiles_ * row[-1])] for row in cdf])

    def transform(self, X):
        x = X.reset_index(drop=True).copy()
        # Обратная формула аннуитета восстанавливает сумму кредита по платежу.
        rate = x.InterestRate / 12
        principal = x.MonthlyLoanPayment * (1 - (1 + rate) ** (-x.LoanDuration)) / rate
        x["LoanAmount"] = x.LoanAmount.fillna(principal)
        missing = x.CreditScore.isna()
        filled = x.fillna(self.medians_)
        basis = risk_features(filled).astype(float)
        if missing.any():
            partial = x[missing]
            count = len(self.asset_draws_)
            sim = partial.loc[partial.index.repeat(count)].copy()
            sim["CreditScore"] = self._credit_draws(partial).ravel()
            assets = sim.SavingsAccountBalance + np.tile(self.asset_draws_, len(partial))
            sim["TotalAssets"] = sim.TotalAssets.fillna(assets)
            sim["NetWorth"] = sim.NetWorth.fillna((sim.TotalAssets - sim.TotalLiabilities).clip(lower=1000))
            sim["BankruptcyHistory"] = sim.BankruptcyHistory.fillna(
                pd.Series(np.tile(self.bankruptcy_draws_, len(partial)).astype(float), index=sim.index))
            scenarios = risk_features(sim.fillna(self.medians_))
            basis.loc[missing] = scenarios.groupby(level=0).mean()
        basis["missing_credit"] = missing.astype(float)
        basis.index = X.index
        return basis
