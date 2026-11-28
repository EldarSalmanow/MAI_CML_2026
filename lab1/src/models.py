from itertools import repeat
from typing import Self

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, RegressorMixin

from .config import SEED, Method, Penalty
from .metrics import mse
from .preprocessing import DemoSplit, center_columns, regression_inputs


LP_EPS = 1e-12


class LinearRegressionCustom(RegressorMixin, BaseEstimator):
    """Fit a linear model with an unpenalized intercept.

    The data term is SSE / (2 * n). L1 and ElasticNet use sklearn's alpha
    convention. L2 adds alpha * sum(w**2) / (2 * n), as in Ridge. Lp adds
    alpha / (n * p) times the sum of the smoothed powers of the weights.
    Lp with p=2 is equivalent to L2. For p<1 the objective is nonconvex.
    The analytical method supports zero or purely quadratic penalties.
    """

    def __init__(
        self,
        method: Method = "analytical",
        reg: Penalty | None = None,
        alpha: float = 1.,
        l1_ratio: float = .5,
        p: float = 2.,
        lr: float = .1,
        n_iters: int = 1000,
        batch_size: int = 32,
        tol: float = 1e-10,
        random_state: int | None = SEED,
        lr_decay: float = .01,
    ) -> None:
        self.method = method
        self.reg = reg
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.p = p
        self.lr = lr
        self.n_iters = n_iters
        self.batch_size = batch_size
        self.tol = tol
        self.random_state = random_state
        self.lr_decay = lr_decay

    def _penalties(self, n):
        if self.reg is None:
            return 0.0, 0.0, 0.0
        if self.reg == "l1":
            return self.alpha, 0.0, 0.0
        if self.reg == "l2" or (self.reg == "lp" and self.p == 2):
            return 0.0, self.alpha / n, 0.0
        if self.reg == "elasticnet":
            return self.alpha * self.l1_ratio, self.alpha * (1 - self.l1_ratio), 0.0
        if self.reg == "lp":
            return 0.0, 0.0, self.alpha / n
        raise ValueError(f"Unknown regularization: {self.reg}")

    def _solve_analytical(self, X, y, penalties):
        l1, l2, lp = penalties
        if l1 or lp:
            raise ValueError("The analytical method needs a quadratic penalty. Use gd or sgd for this penalty.")
        alpha = self.alpha if self.reg in ("l2", "lp") else l2 * len(y)
        if alpha == 0:
            return np.linalg.lstsq(X, y, rcond=None)[0]
        gram = X.T @ X
        gram[np.diag_indices_from(gram)] += alpha
        return np.linalg.solve(gram, X.T @ y)

    def _solve_gd(self, X, y, penalties):
        curvature = np.linalg.norm(X, ord=2) ** 2 / len(y)
        batches = repeat((slice(None),), self.n_iters)
        return self._optimize(X, y, penalties, curvature, batches)

    def _solve_sgd(self, X, y, penalties):
        curvature = np.max(np.einsum("ij,ij->i", X, X))
        rng = np.random.default_rng(self.random_state)
        cuts = range(self.batch_size, len(y), self.batch_size)
        batches = (np.split(rng.permutation(len(y)), cuts) for _ in range(self.n_iters))
        return self._optimize(X, y, penalties, curvature, batches, stochastic=True)

    def _objective(self, X, y, weights, penalties):
        l1, l2, lp = penalties
        loss = 0.5 * np.mean((X @ weights - y) ** 2)
        loss += l1 * np.abs(weights).sum() + 0.5 * l2 * (weights @ weights)
        if lp:
            powers = (weights**2 + LP_EPS) ** (self.p / 2)
            loss += (lp / self.p) * np.sum(powers - LP_EPS ** (self.p / 2))
        return loss

    def _gradient_step(self, X, y, weights, step, penalties):
        l1, l2, lp = penalties
        gradient = X.T @ ((X @ weights - y) / len(y))
        gradient += l2 * weights
        if lp:
            gradient += lp * weights * (weights**2 + LP_EPS) ** (self.p / 2 - 1)
        proposal = weights - step * gradient
        if l1:
            proposal = np.sign(proposal) * np.maximum(np.abs(proposal) - step * l1, 0)
        return proposal

    def _optimize(self, X, y, penalties, curvature, epochs, *, stochastic=False):
        _, l2, _ = penalties
        step = min(self.lr, 1 / max(curvature + l2, np.finfo(float).tiny))
        weights = np.zeros(X.shape[1], dtype=np.float64)
        best_weights = weights
        previous_loss = best_loss = self._objective(X, y, weights, penalties)
        if previous_loss == 0:
            return weights
        epsilon = np.finfo(float).eps

        for epoch, batches in enumerate(epochs):
            epoch_step = step / (1 + self.lr_decay * epoch) if stochastic else step
            with np.errstate(over="ignore", invalid="ignore"):
                proposal = weights
                for batch in batches:
                    proposal = self._gradient_step(X[batch], y[batch], proposal, epoch_step, penalties)
                loss = self._objective(X, y, proposal, penalties)
            # Allow mini-batch noise and retry with a smaller step after a divergent update.
            limit = 2 * previous_loss if stochastic else previous_loss
            if not np.isfinite(loss) or loss > limit + epsilon * max(1.0, previous_loss):
                step *= 0.5
                continue
            change = np.max(np.abs(proposal - weights))
            weights, previous_loss = proposal, loss
            if loss <= best_loss:
                best_weights, best_loss = weights, loss
            if not stochastic and change <= self.tol * max(epsilon, np.max(np.abs(weights))):
                break
        return best_weights

    def _center_training_data(self, features, target, sample_weight):
        if sample_weight is None:
            centered, feature_mean = center_columns(features)
            target_mean = target.mean()
            return centered, target - target_mean, feature_mean, target_mean

        if self.method != "analytical":
            raise ValueError("Sample weights require the analytical method.")
        weights = np.asarray(sample_weight, dtype=float)
        if (
            weights.shape != target.shape or not np.isfinite(weights).all()
            or np.any(weights < 0) or not np.any(weights > 0)
        ):
            raise ValueError("Supply one finite nonnegative weight per row, with at least one positive weight.")
        feature_mean = np.average(features, axis=0, weights=weights)
        target_mean = np.average(target, weights=weights)
        root_weights = np.sqrt(weights)
        centered = (features - feature_mean) * root_weights[:, None]
        centered_target = (target - target_mean) * root_weights
        return centered, centered_target, feature_mean, target_mean

    def fit(self, X: ArrayLike, y: ArrayLike, *, sample_weight: ArrayLike | None = None) -> Self:
        solvers = {"analytical": self._solve_analytical, "gd": self._solve_gd, "sgd": self._solve_sgd}
        solve = solvers.get(self.method)
        if solve is None:
            raise ValueError(f"Unknown fit method: {self.method}")
        features, target = regression_inputs(X, y)
        centered, centered_target, feature_mean, target_mean = self._center_training_data(
            features, target, sample_weight
        )
        self.coef_ = solve(centered, centered_target, self._penalties(len(target)))
        self.intercept_ = float(target_mean - feature_mean @ self.coef_)
        self.n_features_in_ = features.shape[1]
        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_


def compare_models_with_sklearn(demo: DemoSplit, *, seed: int = SEED) -> pd.DataFrame:
    """Compare the three solvers on the same held-out rows."""
    from sklearn.linear_model import LinearRegression, SGDRegressor

    ols = LinearRegression().fit(demo.X_train, demo.y_train)
    sgd = SGDRegressor(random_state=seed, max_iter=1500, tol=1e-6).fit(demo.X_train, demo.y_train)
    rows = []
    for method, reference in (("analytical", ols), ("gd", ols), ("sgd", sgd)):
        model = LinearRegressionCustom(method=method, n_iters=1500, random_state=seed)
        model.fit(demo.X_train, demo.y_train)
        rows.append((method, mse(demo.y_val, model.predict(demo.X_val)),
                     mse(demo.y_val, reference.predict(demo.X_val))))
    return pd.DataFrame(rows, columns=["Метод", "MSE NumPy", "MSE sklearn"])


def compare_regularization(demo: DemoSplit, alpha: float = .1) -> pd.DataFrame:
    """Check penalties with sklearn counterparts and demonstrate three Lp powers."""
    from sklearn.linear_model import ElasticNet, Lasso, Ridge

    references = {
        "l1": Lasso(alpha=alpha, tol=1e-10),
        "l2": Ridge(alpha=alpha),
        "elasticnet": ElasticNet(alpha=alpha, l1_ratio=.5, tol=1e-10),
    }
    rows = []
    for penalty, reference in references.items():
        model = LinearRegressionCustom(method="gd", reg=penalty, alpha=alpha).fit(demo.X_train, demo.y_train)
        prediction = model.predict(demo.X_val)
        expected = reference.fit(demo.X_train, demo.y_train).predict(demo.X_val)
        np.testing.assert_allclose(prediction, expected, atol=1e-5)
        rows.append((penalty, mse(demo.y_val, prediction), f"{mse(demo.y_val, expected):.4f}"))

    for power in (1.5, 2., 3.):
        model = LinearRegressionCustom(method="gd", reg="lp", p=power, alpha=alpha).fit(demo.X_train, demo.y_train)
        prediction = model.predict(demo.X_val)
        reference_mse = "—"
        if power == 2:
            expected = references["l2"].predict(demo.X_val)
            np.testing.assert_allclose(prediction, expected, atol=1e-5)
            reference_mse = f"{mse(demo.y_val, expected):.4f}"
        rows.append((f"Lp, p={power:g}", mse(demo.y_val, prediction), reference_mse))
    return pd.DataFrame(rows, columns=["Штраф", "MSE NumPy", "MSE sklearn"])
