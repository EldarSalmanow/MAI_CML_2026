import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge, SGDRegressor

from .config import SEED
from .metrics import mse
from .preprocessing import DemoSplit, center_columns, regression_inputs


class LinearRegressionCustom(RegressorMixin, BaseEstimator):
    """Линейная регрессия (аналитический метод, GD, SGD) с L1, L2, ElasticNet и Lp."""

    def __init__(
        self,
        method="analytical",
        reg=None,
        alpha=1.0,
        l1_ratio=0.5,
        p=2.0,
        lr=0.1,
        n_iters=1000,
        batch_size=32,
        tol=1e-10,
        random_state=SEED,
        lr_decay=0.01,
    ):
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
        raise ValueError(f"Неизвестная регуляризация: {self.reg}")

    def _loss(self, X, y, w, l1, l2, lp):
        loss = 0.5 * np.mean((X @ w - y) ** 2) + l1 * np.sum(np.abs(w)) + 0.5 * l2 * (w @ w)
        if lp:
            loss += (lp / self.p) * np.sum((w**2 + 1e-12) ** (self.p / 2))
        return loss

    def _step(self, X, y, w, lr, l1, l2, lp):
        grad = X.T @ ((X @ w - y) / len(y)) + l2 * w
        if lp:
            grad += lp * w * (w**2 + 1e-12) ** (self.p / 2 - 1)
        w_new = w - lr * grad
        if l1:
            w_new = np.sign(w_new) * np.maximum(np.abs(w_new) - lr * l1, 0)
        return w_new

    def _optimize(self, X, y, l1, l2, lp, stochastic=False):
        n, d = X.shape
        curvature = np.sum(X**2, axis=1).max() if stochastic else np.linalg.norm(X, 2) ** 2 / n
        step = min(self.lr, 1.0 / max(curvature + l2, 1e-12))
        w = np.zeros(d)
        best_w, best_loss = w, self._loss(X, y, w, l1, l2, lp)
        prev_loss = best_loss
        rng = np.random.default_rng(self.random_state)

        for epoch in range(self.n_iters):
            lr = step / (1 + self.lr_decay * epoch) if stochastic else step
            w_new = w
            if stochastic:
                perm = rng.permutation(n)
                for i in range(0, n, self.batch_size):
                    idx = perm[i : i + self.batch_size]
                    w_new = self._step(X[idx], y[idx], w_new, lr, l1, l2, lp)
            else:
                w_new = self._step(X, y, w_new, lr, l1, l2, lp)

            loss = self._loss(X, y, w_new, l1, l2, lp)
            limit = 2 * prev_loss if stochastic else prev_loss
            if not np.isfinite(loss) or loss > limit + 1e-12 * max(1.0, prev_loss):
                step *= 0.5
                continue

            change = np.max(np.abs(w_new - w))
            w, prev_loss = w_new, loss
            if loss <= best_loss:
                best_w, best_loss = w, loss
            if not stochastic and change <= self.tol * max(1e-12, np.max(np.abs(w))):
                break
        return best_w

    def fit(self, X, y):
        X, y = regression_inputs(X, y)
        X_c, x_mean = center_columns(X)
        y_mean = y.mean()
        y_c = y - y_mean

        l1, l2, lp = self._penalties(len(y))
        if self.method == "analytical":
            if l1 or lp:
                raise ValueError("Аналитический метод поддерживает только L2 (или Lp при p=2).")
            if l2 == 0:
                self.coef_ = np.linalg.lstsq(X_c, y_c, rcond=None)[0]
            else:
                alpha = self.alpha if self.reg in ("l2", "lp") else l2 * len(y)
                gram = X_c.T @ X_c + alpha * np.eye(X_c.shape[1])
                self.coef_ = np.linalg.solve(gram, X_c.T @ y_c)
        elif self.method in ("gd", "sgd"):
            self.coef_ = self._optimize(X_c, y_c, l1, l2, lp, stochastic=(self.method == "sgd"))
        else:
            raise ValueError(f"Неизвестный метод: {self.method}")

        self.intercept_ = float(y_mean - x_mean @ self.coef_)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_


def compare_models_with_sklearn(demo: DemoSplit, seed=SEED):
    ols = LinearRegression().fit(demo.X_train, demo.y_train)
    sgd = SGDRegressor(random_state=seed, max_iter=1500, tol=1e-6).fit(demo.X_train, demo.y_train)
    rows = []
    for method, ref in (("analytical", ols), ("gd", ols), ("sgd", sgd)):
        model = LinearRegressionCustom(method=method, n_iters=1500, random_state=seed).fit(demo.X_train, demo.y_train)
        rows.append((method, mse(demo.y_val, model.predict(demo.X_val)), mse(demo.y_val, ref.predict(demo.X_val))))
    return pd.DataFrame(rows, columns=["Метод", "MSE NumPy", "MSE sklearn"])


def compare_regularization(demo: DemoSplit, alpha=0.1):
    refs = {
        "l1": Lasso(alpha=alpha, tol=1e-10),
        "l2": Ridge(alpha=alpha),
        "elasticnet": ElasticNet(alpha=alpha, l1_ratio=0.5, tol=1e-10),
    }
    rows = []
    for reg, ref in refs.items():
        pred = LinearRegressionCustom(method="gd", reg=reg, alpha=alpha).fit(demo.X_train, demo.y_train).predict(demo.X_val)
        exp = ref.fit(demo.X_train, demo.y_train).predict(demo.X_val)
        np.testing.assert_allclose(pred, exp, atol=1e-5)
        rows.append((reg, mse(demo.y_val, pred), f"{mse(demo.y_val, exp):.4f}"))

    for p in (1.5, 2.0, 3.0):
        pred = LinearRegressionCustom(method="gd", reg="lp", p=p, alpha=alpha).fit(demo.X_train, demo.y_train).predict(demo.X_val)
        if p == 2:
            exp = refs["l2"].predict(demo.X_val)
            np.testing.assert_allclose(pred, exp, atol=1e-5)
            ref_mse = f"{mse(demo.y_val, exp):.4f}"
        else:
            ref_mse = "—"
        rows.append((f"Lp, p={p:g}", mse(demo.y_val, pred), ref_mse))
    return pd.DataFrame(rows, columns=["Штраф", "MSE NumPy", "MSE sklearn"])


# from itertools import repeat
# from typing import Self
#
# import numpy as np
# import pandas as pd
# from numpy.typing import ArrayLike
# from sklearn.base import BaseEstimator, RegressorMixin
#
# from .config import SEED, Method, Penalty
# from .metrics import mse
# from .preprocessing import DemoSplit, center_columns, regression_inputs
#
#
# LP_EPS = 1e-12
#
#
# class LinearRegressionCustom(RegressorMixin, BaseEstimator):
#     """Fit a linear model with an unpenalized intercept.
#
#     The data term is SSE / (2 * n). L1 and ElasticNet use sklearn's alpha
#     convention. L2 adds alpha * sum(w**2) / (2 * n), as in Ridge. Lp adds
#     alpha / (n * p) times the sum of the smoothed powers of the weights.
#     Lp with p=2 is equivalent to L2. For p<1 the objective is nonconvex.
#     The analytical method supports zero or purely quadratic penalties.
#     """
#
#     def __init__(
#         self,
#         method: Method = "analytical",
#         reg: Penalty | None = None,
#         alpha: float = 1.,
#         l1_ratio: float = .5,
#         p: float = 2.,
#         lr: float = .1,
#         n_iters: int = 1000,
#         batch_size: int = 32,
#         tol: float = 1e-10,
#         random_state: int | None = SEED,
#         lr_decay: float = .01,
#     ) -> None:
#         self.method = method
#         self.reg = reg
#         self.alpha = alpha
#         self.l1_ratio = l1_ratio
#         self.p = p
#         self.lr = lr
#         self.n_iters = n_iters
#         self.batch_size = batch_size
#         self.tol = tol
#         self.random_state = random_state
#         self.lr_decay = lr_decay
#
#     def _penalties(self, n):
#         if self.reg is None:
#             return 0.0, 0.0, 0.0
#         if self.reg == "l1":
#             return self.alpha, 0.0, 0.0
#         if self.reg == "l2" or (self.reg == "lp" and self.p == 2):
#             return 0.0, self.alpha / n, 0.0
#         if self.reg == "elasticnet":
#             return self.alpha * self.l1_ratio, self.alpha * (1 - self.l1_ratio), 0.0
#         if self.reg == "lp":
#             return 0.0, 0.0, self.alpha / n
#         raise ValueError(f"Unknown regularization: {self.reg}")
#
#     def _solve_analytical(self, X, y, penalties):
#         l1, l2, lp = penalties
#         if l1 or lp:
#             raise ValueError("The analytical method needs a quadratic penalty. Use gd or sgd for this penalty.")
#         alpha = self.alpha if self.reg in ("l2", "lp") else l2 * len(y)
#         if alpha == 0:
#             return np.linalg.lstsq(X, y, rcond=None)[0]
#         gram = X.T @ X
#         gram[np.diag_indices_from(gram)] += alpha
#         return np.linalg.solve(gram, X.T @ y)
#
#     def _solve_gd(self, X, y, penalties):
#         curvature = np.linalg.norm(X, ord=2) ** 2 / len(y)
#         batches = repeat((slice(None),), self.n_iters)
#         return self._optimize(X, y, penalties, curvature, batches)
#
#     def _solve_sgd(self, X, y, penalties):
#         curvature = np.max(np.einsum("ij,ij->i", X, X))
#         rng = np.random.default_rng(self.random_state)
#         cuts = range(self.batch_size, len(y), self.batch_size)
#         batches = (np.split(rng.permutation(len(y)), cuts) for _ in range(self.n_iters))
#         return self._optimize(X, y, penalties, curvature, batches, stochastic=True)
#
#     def _objective(self, X, y, weights, penalties):
#         l1, l2, lp = penalties
#         loss = 0.5 * np.mean((X @ weights - y) ** 2)
#         loss += l1 * np.abs(weights).sum() + 0.5 * l2 * (weights @ weights)
#         if lp:
#             powers = (weights**2 + LP_EPS) ** (self.p / 2)
#             loss += (lp / self.p) * np.sum(powers - LP_EPS ** (self.p / 2))
#         return loss
#
#     def _gradient_step(self, X, y, weights, step, penalties):
#         l1, l2, lp = penalties
#         gradient = X.T @ ((X @ weights - y) / len(y))
#         gradient += l2 * weights
#         if lp:
#             gradient += lp * weights * (weights**2 + LP_EPS) ** (self.p / 2 - 1)
#         proposal = weights - step * gradient
#         if l1:
#             proposal = np.sign(proposal) * np.maximum(np.abs(proposal) - step * l1, 0)
#         return proposal
#
#     def _optimize(self, X, y, penalties, curvature, epochs, *, stochastic=False):
#         _, l2, _ = penalties
#         step = min(self.lr, 1 / max(curvature + l2, np.finfo(float).tiny))
#         weights = np.zeros(X.shape[1], dtype=np.float64)
#         best_weights = weights
#         previous_loss = best_loss = self._objective(X, y, weights, penalties)
#         if previous_loss == 0:
#             return weights
#         epsilon = np.finfo(float).eps
#
#         for epoch, batches in enumerate(epochs):
#             epoch_step = step / (1 + self.lr_decay * epoch) if stochastic else step
#             with np.errstate(over="ignore", invalid="ignore"):
#                 proposal = weights
#                 for batch in batches:
#                     proposal = self._gradient_step(X[batch], y[batch], proposal, epoch_step, penalties)
#                 loss = self._objective(X, y, proposal, penalties)
#             # Allow mini-batch noise and retry with a smaller step after a divergent update.
#             limit = 2 * previous_loss if stochastic else previous_loss
#             if not np.isfinite(loss) or loss > limit + epsilon * max(1.0, previous_loss):
#                 step *= 0.5
#                 continue
#             change = np.max(np.abs(proposal - weights))
#             weights, previous_loss = proposal, loss
#             if loss <= best_loss:
#                 best_weights, best_loss = weights, loss
#             if not stochastic and change <= self.tol * max(epsilon, np.max(np.abs(weights))):
#                 break
#         return best_weights
#
#     def _center_training_data(self, features, target, sample_weight):
#         if sample_weight is None:
#             centered, feature_mean = center_columns(features)
#             target_mean = target.mean()
#             return centered, target - target_mean, feature_mean, target_mean
#
#         if self.method != "analytical":
#             raise ValueError("Sample weights require the analytical method.")
#         weights = np.asarray(sample_weight, dtype=float)
#         if (
#             weights.shape != target.shape or not np.isfinite(weights).all()
#             or np.any(weights < 0) or not np.any(weights > 0)
#         ):
#             raise ValueError("Supply one finite nonnegative weight per row, with at least one positive weight.")
#         feature_mean = np.average(features, axis=0, weights=weights)
#         target_mean = np.average(target, weights=weights)
#         root_weights = np.sqrt(weights)
#         centered = (features - feature_mean) * root_weights[:, None]
#         centered_target = (target - target_mean) * root_weights
#         return centered, centered_target, feature_mean, target_mean
#
#     def fit(self, X: ArrayLike, y: ArrayLike, *, sample_weight: ArrayLike | None = None) -> Self:
#         solvers = {"analytical": self._solve_analytical, "gd": self._solve_gd, "sgd": self._solve_sgd}
#         solve = solvers.get(self.method)
#         if solve is None:
#             raise ValueError(f"Unknown fit method: {self.method}")
#         features, target = regression_inputs(X, y)
#         centered, centered_target, feature_mean, target_mean = self._center_training_data(
#             features, target, sample_weight
#         )
#         self.coef_ = solve(centered, centered_target, self._penalties(len(target)))
#         self.intercept_ = float(target_mean - feature_mean @ self.coef_)
#         self.n_features_in_ = features.shape[1]
#         return self
#
#     def predict(self, X: ArrayLike) -> np.ndarray:
#         return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_
#
#
# def compare_models_with_sklearn(demo: DemoSplit, *, seed: int = SEED) -> pd.DataFrame:
#     """Compare the three solvers on the same held-out rows."""
#     from sklearn.linear_model import LinearRegression, SGDRegressor
#
#     ols = LinearRegression().fit(demo.X_train, demo.y_train)
#     sgd = SGDRegressor(random_state=seed, max_iter=1500, tol=1e-6).fit(demo.X_train, demo.y_train)
#     rows = []
#     for method, reference in (("analytical", ols), ("gd", ols), ("sgd", sgd)):
#         model = LinearRegressionCustom(method=method, n_iters=1500, random_state=seed)
#         model.fit(demo.X_train, demo.y_train)
#         rows.append((method, mse(demo.y_val, model.predict(demo.X_val)),
#                      mse(demo.y_val, reference.predict(demo.X_val))))
#     return pd.DataFrame(rows, columns=["Метод", "MSE NumPy", "MSE sklearn"])
#
#
# def compare_regularization(demo: DemoSplit, alpha: float = .1) -> pd.DataFrame:
#     """Check penalties with sklearn counterparts and demonstrate three Lp powers."""
#     from sklearn.linear_model import ElasticNet, Lasso, Ridge
#
#     references = {
#         "l1": Lasso(alpha=alpha, tol=1e-10),
#         "l2": Ridge(alpha=alpha),
#         "elasticnet": ElasticNet(alpha=alpha, l1_ratio=.5, tol=1e-10),
#     }
#     rows = []
#     for penalty, reference in references.items():
#         model = LinearRegressionCustom(method="gd", reg=penalty, alpha=alpha).fit(demo.X_train, demo.y_train)
#         prediction = model.predict(demo.X_val)
#         expected = reference.fit(demo.X_train, demo.y_train).predict(demo.X_val)
#         np.testing.assert_allclose(prediction, expected, atol=1e-5)
#         rows.append((penalty, mse(demo.y_val, prediction), f"{mse(demo.y_val, expected):.4f}"))
#
#     for power in (1.5, 2., 3.):
#         model = LinearRegressionCustom(method="gd", reg="lp", p=power, alpha=alpha).fit(demo.X_train, demo.y_train)
#         prediction = model.predict(demo.X_val)
#         reference_mse = "—"
#         if power == 2:
#             expected = references["l2"].predict(demo.X_val)
#             np.testing.assert_allclose(prediction, expected, atol=1e-5)
#             reference_mse = f"{mse(demo.y_val, expected):.4f}"
#         rows.append((f"Lp, p={power:g}", mse(demo.y_val, prediction), reference_mse))
#     return pd.DataFrame(rows, columns=["Штраф", "MSE NumPy", "MSE sklearn"])
