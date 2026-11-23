from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

FitMethod = Literal["analytical", "gd", "sgd"]
RegType = Literal["none", "l1", "l2", "l1_l2", "lp"]


class LinearRegression:
    """Линейная регрессия с поддержкой analytical/GD/SGD и L1, L2, L1+L2, Lp регуляризаций.

    Минимизируемая функция потерь:
        L(w, b) = (1 / n) * ||X @ w + b - y||_2^2 + R(w)
    """

    def __init__(
        self,
        method: FitMethod = "analytical",
        reg_type: RegType = "none",
        l1_reg: float = 0.0,
        l2_reg: float = 0.0,
        lp_reg: float = 0.0,
        p: float = 2.0,
        lr: float = 0.05,
        lr_decay: float = 0.0,
        n_iters: int = 1000,
        batch_size: int = 1,
        tol: float = 1e-8,
        random_state: int | None = 42,
    ) -> None:
        self.method = method
        self.reg_type = reg_type
        self.l1_reg = l1_reg
        self.l2_reg = l2_reg
        self.lp_reg = lp_reg
        self.p = p
        self.lr = lr
        self.lr_decay = lr_decay
        self.n_iters = n_iters
        self.batch_size = batch_size
        self.tol = tol
        self.random_state = random_state

        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0
        self.loss_history_: list[float] = []

    def _validate_params(self) -> None:
        if self.p <= 0:
            raise ValueError(f"Параметр p в Lp-регуляризации должен быть > 0, получено {self.p}")
        if self.method not in ("analytical", "gd", "sgd"):
            raise ValueError(f"Неизвестный метод обучения: {self.method}")
        if self.reg_type not in ("none", "l1", "l2", "l1_l2", "lp"):
            raise ValueError(f"Неизвестный тип регуляризации: {self.reg_type}")

    def _reg_loss(self, w: np.ndarray) -> float:
        """Значение штрафа регуляризации для текущих весов w (bias не штрафуется)."""
        if self.reg_type == "none":
            return 0.0
        if self.reg_type == "l1":
            return float(self.l1_reg * np.sum(np.abs(w)))
        if self.reg_type == "l2":
            return float(self.l2_reg * np.sum(w ** 2))
        if self.reg_type == "l1_l2":
            return float(self.l1_reg * np.sum(np.abs(w)) + self.l2_reg * np.sum(w ** 2))
        if self.reg_type == "lp":
            return float(self.lp_reg * np.sum(np.abs(w) ** self.p))
        return 0.0

    def _reg_grad(self, w: np.ndarray) -> np.ndarray:
        """Градиент (или субградиент) штрафа регуляризации по весам w."""
        if self.reg_type == "none":
            return np.zeros_like(w)
        if self.reg_type == "l1":
            return self.l1_reg * np.sign(w)
        if self.reg_type == "l2":
            return 2.0 * self.l2_reg * w
        if self.reg_type == "l1_l2":
            return self.l1_reg * np.sign(w) + 2.0 * self.l2_reg * w
        if self.reg_type == "lp":
            if self.p == 1.0:
                return self.lp_reg * np.sign(w)
            # Защита от деления на 0 (|w|^(p-1) при p < 1 и w == 0)
            safe_grad = np.zeros_like(w)
            mask = np.abs(w) > 1e-12
            safe_grad[mask] = (
                self.lp_reg * self.p * (np.abs(w[mask]) ** (self.p - 1.0)) * np.sign(w[mask])
            )
            return safe_grad
        return np.zeros_like(w)

    def _fit_analytical(self, X: np.ndarray, y: np.ndarray) -> None:
        n_samples, n_features = X.shape

        # Проверка: замкнутая аналитическая формула существует только без L1 / при p == 2
        if self.reg_type in ("l1", "l1_l2") and self.l1_reg > 0:
            raise ValueError("L1-регуляризация не имеет аналитической формулы; используйте 'gd' или 'sgd'.")
        if self.reg_type == "lp" and self.p != 2.0 and self.lp_reg > 0:
            raise ValueError("Lp-регуляризация при p != 2 не имеет аналитической формулы; используйте 'gd' или 'sgd'.")

        # Добавляем столбец единиц для свободного члена (bias)
        X_b = np.column_stack([np.ones(n_samples, dtype=np.float64), X])

        # Определяем коэффициент L2 штрафа (с учётом множителя n из-за 1/n в MSE)
        lambda_l2 = 0.0
        if self.reg_type in ("l2", "l1_l2"):
            lambda_l2 = self.l2_reg
        elif self.reg_type == "lp" and self.p == 2.0:
            lambda_l2 = self.lp_reg

        reg_matrix = np.zeros((n_features + 1, n_features + 1), dtype=np.float64)
        if lambda_l2 > 0.0:
            # Bias (индекс 0) НЕ регуляризируется!
            np.fill_diagonal(reg_matrix[1:, 1:], n_samples * lambda_l2)

        # Используем pinv для численной стабильности при мультиколлинеарности
        theta = np.linalg.pinv(X_b.T @ X_b + reg_matrix) @ (X_b.T @ y)
        self.bias_ = float(theta[0])
        self.weights_ = theta[1:]

        loss = float(np.mean((X @ self.weights_ + self.bias_ - y) ** 2) + self._reg_loss(self.weights_))
        self.loss_history_ = [loss]

    def _fit_gd(self, X: np.ndarray, y: np.ndarray) -> None:
        n_samples, n_features = X.shape
        w = np.zeros(n_features, dtype=np.float64)
        b = 0.0
        self.loss_history_ = []

        for epoch in range(self.n_iters):
            y_pred = X @ w + b
            error = y_pred - y
            loss = float(np.mean(error ** 2) + self._reg_loss(w))
            self.loss_history_.append(loss)

            if epoch > 0 and abs(self.loss_history_[-2] - loss) < self.tol:
                break

            grad_w = (2.0 / n_samples) * (X.T @ error) + self._reg_grad(w)
            grad_b = (2.0 / n_samples) * float(np.sum(error))

            step_lr = self.lr / (1.0 + self.lr_decay * epoch)
            w -= step_lr * grad_w
            b -= step_lr * grad_b

        self.weights_ = w
        self.bias_ = float(b)

    def _fit_sgd(self, X: np.ndarray, y: np.ndarray) -> None:
        n_samples, n_features = X.shape
        w = np.zeros(n_features, dtype=np.float64)
        b = 0.0
        self.loss_history_ = []

        rng = np.random.default_rng(self.random_state)
        batch_size = max(1, min(self.batch_size, n_samples))

        for epoch in range(self.n_iters):
            indices = rng.permutation(n_samples)
            step_lr = self.lr / (1.0 + self.lr_decay * epoch)

            for start in range(0, n_samples, batch_size):
                batch_idx = indices[start : start + batch_size]
                X_batch = X[batch_idx]
                y_batch = y[batch_idx]
                m = len(batch_idx)

                error = X_batch @ w + b - y_batch
                grad_w = (2.0 / m) * (X_batch.T @ error) + self._reg_grad(w)
                grad_b = (2.0 / m) * float(np.sum(error))

                w -= step_lr * grad_w
                b -= step_lr * grad_b

            full_error = X @ w + b - y
            loss = float(np.mean(full_error ** 2) + self._reg_loss(w))
            self.loss_history_.append(loss)

        self.weights_ = w
        self.bias_ = float(b)

    def fit(self, X: ArrayLike, y: ArrayLike) -> LinearRegression:
        """Обучает модель выбранным методом."""
        self._validate_params()
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).ravel()

        if self.method == "analytical":
            self._fit_analytical(X_arr, y_arr)
        elif self.method == "gd":
            self._fit_gd(X_arr, y_arr)
        elif self.method == "sgd":
            self._fit_sgd(X_arr, y_arr)

        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Возвращает вектор предсказаний для матрицы признаков X."""
        if self.weights_ is None:
            raise RuntimeError("Модель не обучена! Сначала вызовите fit().")
        X_arr = np.asarray(X, dtype=np.float64)
        return X_arr @ self.weights_ + self.bias_
