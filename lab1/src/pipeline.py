import numpy as np

from .features import RiskFeatures
from .linear_regression import LinearRegression
from .preprocessing import StandardScaler


class RiskScoreModel:
    """Финансовые признаки и линейная регрессия с L2-штрафом."""

    def fit(self, X, y):
        self.features_ = RiskFeatures().fit(X)
        basis = self.features_.transform(X)
        self.scaler_ = StandardScaler().fit(basis)
        # У локальных взаимодействий меньше наблюдений: сильнее сжимаем их коэффициенты.
        self.penalty_scale_ = np.where(basis.columns.str.startswith("local_"), np.sqrt(1000), 1)
        self.penalty_scale_[basis.columns.str.startswith("step_")] = np.sqrt(500)
        matrix = self.scaler_.transform(basis) / self.penalty_scale_
        t = basis.transition.to_numpy()
        weights = 1 / (6.25 + 300 * t * (1 - t) + 25 * basis.missing_credit.to_numpy())
        self.x_mean_ = np.average(matrix, weights=weights, axis=0)
        self.y_mean_ = np.average(y, weights=weights)
        root_w = np.sqrt(weights / weights.mean())
        self.model_ = LinearRegression(penalty="l2", alpha=1 / len(y), fit_intercept=False)
        self.model_.fit((matrix - self.x_mean_) * root_w[:, None], (y - self.y_mean_) * root_w)
        return self

    def predict(self, X):
        basis = self.features_.transform(X)
        matrix = self.scaler_.transform(basis) / self.penalty_scale_
        return self.y_mean_ + self.model_.predict(matrix - self.x_mean_)

