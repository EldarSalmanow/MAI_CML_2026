import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeRegressor


class GradientBoostingClassifier(ClassifierMixin, BaseEstimator):
    """Деревья, обученные на антиградиенте бинарной логистической потери."""

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3,
                 min_samples_leaf=15, subsample=1.0, n_iter_no_change=None,
                 tol=1e-4, random_state=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol
        self.random_state = random_state

    @staticmethod
    def _log_loss(y, raw):
        return float(np.logaddexp(0, np.where(y, -raw, raw)).mean())

    def fit(self, X, y, *, eval_set=None):
        if self.n_iter_no_change is not None and eval_set is None:
            raise ValueError("Для ранней остановки передайте eval_set=(X_val, y_val).")
        X = np.asarray(X, dtype=np.float32)
        self.n_features_in_ = X.shape[1]
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("Для обучения нужны ровно два класса.")
        target = np.asarray(y) == self.classes_[1]
        prior = target.mean()
        self.initial_score_ = float(np.log(prior) - np.log1p(-prior))
        raw = np.full(len(X), self.initial_score_)
        self.estimators_ = []
        self.train_loss_ = [self._log_loss(target, raw)]
        self.val_loss_ = []
        if eval_set is not None:
            X_val, y_val = eval_set
            X_val = np.asarray(X_val, dtype=np.float32)
            val_target = np.asarray(y_val) == self.classes_[1]
            val_raw = np.full(len(X_val), self.initial_score_)
            self.val_loss_.append(self._log_loss(val_target, val_raw))
            progress_loss = self.val_loss_[0]
            last_progress = 0

        rng = np.random.default_rng(self.random_state)
        n_samples = max(1, int(len(X) * self.subsample))
        all_rows = np.arange(len(X))
        for step in range(1, self.n_estimators + 1):
            probability = expit(raw)
            residuals = target - probability
            rows = all_rows if n_samples == len(X) else rng.choice(all_rows, n_samples, replace=False)
            tree = DecisionTreeRegressor(max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                                         random_state=int(rng.integers(2**31 - 1)))
            tree.fit(X[rows], residuals[rows])
            leaves = tree.apply(X)

            # Шаг Ньютона в каждом листе по объектам подвыборки.
            n_nodes = tree.tree_.node_count
            gradient = np.bincount(leaves[rows], weights=residuals[rows], minlength=n_nodes)
            hessian = probability[rows] * expit(-raw[rows])
            curvature = np.bincount(leaves[rows], weights=hessian, minlength=n_nodes)
            values = (gradient / np.maximum(curvature, 1e-12)).clip(-10, 10)
            self.estimators_.append((tree, values))
            raw += self.learning_rate * values[leaves]
            self.train_loss_.append(self._log_loss(target, raw))

            if eval_set is not None:
                val_raw += self.learning_rate * values[tree.apply(X_val)]
                loss = self._log_loss(val_target, val_raw)
                self.val_loss_.append(loss)
                if loss < progress_loss - self.tol:
                    progress_loss, last_progress = loss, step
                if self.n_iter_no_change is not None and step - last_progress >= self.n_iter_no_change:
                    break

        if self.n_iter_no_change is not None:
            self.estimators_ = self.estimators_[:np.argmin(self.val_loss_)]
        self.best_iteration_ = len(self.estimators_)
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=np.float32)
        raw = np.full(len(X), self.initial_score_)
        for tree, values in self.estimators_:
            raw += self.learning_rate * values[tree.apply(X)]
        return raw

    def predict_proba(self, X):
        raw = self.decision_function(X)
        return np.column_stack((expit(-raw), expit(raw)))

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]
