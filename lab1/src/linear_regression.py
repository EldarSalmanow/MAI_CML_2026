from typing import Literal, Optional
import numpy as np


SolverType = Literal["analytical", "gd", "sgd"]
PenaltyType = Optional[Literal["l1", "l2", "l1_l2", "lp"]]


class LinearRegression:
    """
    Линейная регрессия с поддержкой аналитического решения, GD, SGD
    и различных типов регуляризации (L1, L2, ElasticNet / L1+L2, Lp).
    """

    def __init__(
        self,
        solver: SolverType = "analytical",
        learning_rate: float = 0.01,
        n_iters: int = 1000,
        batch_size: int = 1,
        tol: float = 1e-6,
        penalty: PenaltyType = None,
        alpha: float = 0.0,
        l1_ratio: float = 0.5,
        p: float = 2.0,
        fit_intercept: bool = True,
        random_state: Optional[int] = None
    ) -> None:
        self.solver = solver
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.batch_size = batch_size
        self.tol = tol
        self.penalty = penalty
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.p = p
        self.fit_intercept = fit_intercept
        self.random_state = random_state

        self.weights_: Optional[np.ndarray] = None
        self.bias_: float = 0.0
        self.loss_history_: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegression":
        """Обучает модель выбранным методом оптимизации."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        self.weights_ = np.zeros(X.shape[1])
        self.bias_ = 0.0
        self.loss_history_ = []
        solvers = {"analytical": self._fit_analytical, "gd": self._fit_gd, "sgd": self._fit_sgd}
        solvers[self.solver](X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Возвращает предсказания для матрицы признаков X."""
        return np.asarray(X) @ self.weights_ + self.bias_

    def _fit_analytical(self, X: np.ndarray, y: np.ndarray) -> None:
        """Обучение через нормальное уравнение (поддерживает None и L2-регуляризацию)."""
        if self.penalty not in (None, "l2") and self.alpha != 0:
            raise ValueError("Аналитическое решение поддерживает только L2")
        x_mean = X.mean(axis=0) if self.fit_intercept else np.zeros(X.shape[1])
        y_mean = y.mean() if self.fit_intercept else 0.0
        A, b = X - x_mean, y - y_mean
        if self.penalty == "l2" and self.alpha:
            # Дополнительные строки добавляют alpha * ||w||² к MSE.
            ridge = np.sqrt(len(X) * self.alpha) * np.eye(X.shape[1])
            A = np.vstack((A, ridge))
            b = np.concatenate((b, np.zeros(X.shape[1])))
        self.weights_ = np.linalg.lstsq(A, b, rcond=None)[0]
        self.bias_ = float(y_mean - x_mean @ self.weights_)
        self.loss_history_.append(self._compute_loss(y, self.predict(X)))

    def _fit_gd(self, X: np.ndarray, y: np.ndarray) -> None:
        """Обучение методом пакетного градиентного спуска (Batch GD)."""
        for _ in range(self.n_iters):
            self._step(X, y)
            if self._record_loss(X, y):
                break

    def _fit_sgd(self, X: np.ndarray, y: np.ndarray) -> None:
        """Обучение методом стохастического градиентного спуска (SGD)."""
        rng = np.random.default_rng(self.random_state)
        for _ in range(self.n_iters):
            indices = rng.permutation(len(y))
            for start in range(0, len(y), self.batch_size):
                batch = indices[start:start + self.batch_size]
                self._step(X[batch], y[batch])
            if self._record_loss(X, y):
                break

    def _step(self, X, y):
        error = self.predict(X) - y
        gradient = 2 * (X.T @ error) / len(y) + self._compute_reg_gradient(self.weights_)
        self.weights_ -= self.learning_rate * gradient
        if self.fit_intercept:
            self.bias_ -= self.learning_rate * 2 * error.mean()

    def _record_loss(self, X, y):
        history = self.loss_history_
        history.append(self._compute_loss(y, self.predict(X)))
        return len(history) > 1 and abs(history[-2] - history[-1]) < self.tol

    def _compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Вычисляет MSE с учётом штрафа за регуляризацию (для отслеживания сходимости)."""
        loss = np.mean((y_true - y_pred) ** 2)
        w = self.weights_
        if self.penalty == "l1":
            loss += self.alpha * np.abs(w).sum()
        elif self.penalty == "l2":
            loss += self.alpha * (w ** 2).sum()
        elif self.penalty == "l1_l2":
            loss += self.alpha * (self.l1_ratio * np.abs(w).sum()
                                  + (1 - self.l1_ratio) * (w ** 2).sum())
        elif self.penalty == "lp":
            loss += self.alpha * (np.abs(w) ** self.p).sum()
        return float(loss)

    def _compute_reg_gradient(self, weights: np.ndarray) -> np.ndarray:
        """Вычисляет градиент (или субградиент) выбранного регуляризатора по весам."""
        if self.penalty == "l1":
            return self.alpha * np.sign(weights)
        if self.penalty == "l2":
            return 2 * self.alpha * weights
        if self.penalty == "l1_l2":
            return self.alpha * (self.l1_ratio * np.sign(weights)
                                 + 2 * (1 - self.l1_ratio) * weights)
        if self.penalty == "lp":
            gradient = np.zeros_like(weights)
            mask = weights != 0
            gradient[mask] = self.p * np.sign(weights[mask]) * np.abs(weights[mask]) ** (self.p - 1)
            return self.alpha * gradient
        return np.zeros_like(weights)
