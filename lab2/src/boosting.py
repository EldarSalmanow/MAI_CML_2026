import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeRegressor


class GradientBoostingClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self,
                 n_estimators: int = 100,
                 learning_rate: float = 0.1,
                 max_depth: int = 3,
                 min_samples_leaf: int = 15,
                 subsample: float = 1.0,
                 n_iter_no_change: int | None = None,
                 tol: float = 1e-4,
                 random_state=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol
        self.random_state = random_state

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        out = np.empty_like(z, dtype=float)

        pos = z >= 0

        out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))

        exp_z = np.exp(z[~pos])

        out[~pos] = exp_z / (1.0 + exp_z)

        return out

    @staticmethod
    def _log_loss(y: np.ndarray, raw: np.ndarray) -> float:
        return float(np.mean(np.maximum(raw, 0.0) - raw * y + np.log1p(np.exp(-np.abs(raw)))))

    def fit(self, X, y, eval_set=None):
        if self.n_iter_no_change is not None and eval_set is None:
            raise ValueError("Для ранней остановки передайте eval_set=(X_val, y_val).")

        X = np.asarray(X, dtype=float)
        self.classes_ = np.unique(y)
        target = (np.asarray(y) == self.classes_[1]).astype(float)

        prior = np.clip(target.mean(), 1e-15, 1.0 - 1e-15)
        self.initial_score_ = float(np.log(prior / (1.0 - prior)))
        raw = np.full(len(X), self.initial_score_)

        self.estimators_ = []
        self.train_loss_ = [self._log_loss(target, raw)]
        self.val_loss_ = []

        if eval_set is not None:
            X_val, y_val = eval_set
            X_val = np.asarray(X_val, dtype=float)
            val_target = (np.asarray(y_val) == self.classes_[1]).astype(float)
            val_raw = np.full(len(X_val), self.initial_score_)
            self.val_loss_.append(self._log_loss(val_target, val_raw))
            reference_loss, last_improved_step = self.val_loss_[0], 0

        rng = np.random.default_rng(self.random_state)
        sub_size = max(1, int(len(X) * self.subsample))

        for step in range(1, self.n_estimators + 1):
            residuals = target - self._sigmoid(raw)
            if sub_size < len(X):
                rows = rng.choice(len(X), size=sub_size, replace=False)
                X_step, r_step = X[rows], residuals[rows]
            else:
                X_step, r_step = X, residuals

            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                random_state=int(rng.integers(0, 2**31 - 1)),
            )
            tree.fit(X_step, r_step)
            self.estimators_.append(tree)

            raw += self.learning_rate * tree.predict(X)
            self.train_loss_.append(self._log_loss(target, raw))

            if eval_set is not None:
                val_raw += self.learning_rate * tree.predict(X_val)
                val_loss = self._log_loss(val_target, val_raw)

                self.val_loss_.append(val_loss)

                if val_loss < reference_loss - self.tol:
                    reference_loss, last_improved_step = val_loss, step

                if self.n_iter_no_change is not None and step - last_improved_step >= self.n_iter_no_change:
                    break

        if self.n_iter_no_change is not None:
            best_idx = int(np.argmin(self.val_loss_))

            self.estimators_ = self.estimators_[:best_idx]

        self.best_iteration_ = len(self.estimators_)

        return self

    def decision_function(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        raw = np.full(len(X), self.initial_score_)

        for tree in self.estimators_:
            raw += self.learning_rate * tree.predict(X)

        return raw

    def predict_proba(self, X) -> np.ndarray:
        p1 = self._sigmoid(self.decision_function(X))

        return np.column_stack((1.0 - p1, p1))

    def predict(self, X) -> np.ndarray:
        return self.classes_[(self.decision_function(X) > 0).astype(int)]
