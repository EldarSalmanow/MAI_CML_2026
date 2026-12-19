import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.tree import DecisionTreeClassifier

from .metrics import accuracy


class BaggingClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self,
                 estimator=None,
                 n_estimators: int = 50,
                 max_samples=1.0,
                 max_features=1.0,
                 random_state=None):
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self.random_state = random_state

    def _subsample_size(self, param, total: int) -> int:
        if isinstance(param, (int, np.integer)):
            return int(param)

        return max(1, int(param * total))

    def fit(self, X, y):
        X = np.asarray(X)
        n_rows, self.n_features_in_ = X.shape
        sample_size = self._subsample_size(self.max_samples, n_rows)
        feature_size = self._subsample_size(self.max_features, self.n_features_in_)

        base = DecisionTreeClassifier() if self.estimator is None else self.estimator
        rng = np.random.default_rng(self.random_state)

        self.classes_, y_encoded = np.unique(y, return_inverse=True)

        self.estimators_ = []
        self.estimators_features_ = []
        oob_sum = np.zeros((n_rows, len(self.classes_)))
        self.oob_counts_ = np.zeros(n_rows, dtype=int)

        for _ in range(self.n_estimators):
            rows = rng.integers(0, n_rows, size=sample_size)
            features = rng.choice(self.n_features_in_, size=feature_size, replace=False)

            model = clone(base)
            for param in model.get_params():
                if param.split("__")[-1] == "random_state":
                    model.set_params(**{param: int(rng.integers(0, 2**31 - 1))})

            model.fit(X[rows][:, features], y_encoded[rows])
            self.estimators_.append(model)
            self.estimators_features_.append(features)

            in_bag = np.zeros(n_rows, dtype=bool)
            in_bag[rows] = True
            oob_idx = np.where(~in_bag)[0]

            if oob_idx.size > 0:
                proba = model.predict_proba(X[oob_idx][:, features])
                for col_idx, cls in enumerate(model.classes_):
                    oob_sum[oob_idx, cls] += proba[:, col_idx]
                self.oob_counts_[oob_idx] += 1

        covered = self.oob_counts_ > 0

        self.oob_decision_function_ = np.full_like(oob_sum, np.nan)
        self.oob_decision_function_[covered] = oob_sum[covered] / self.oob_counts_[covered, None]
        self.oob_score_ = np.nan

        if covered.any():
            oob_labels = self.oob_decision_function_[covered].argmax(axis=1)
            self.oob_score_ = accuracy(y_encoded[covered], oob_labels)

        return self

    def predict_proba(self, X):
        X = np.asarray(X)

        proba_sum = np.zeros((len(X), len(self.classes_)))

        for model, features in zip(self.estimators_, self.estimators_features_):
            proba = model.predict_proba(X[:, features])

            for col_idx, cls in enumerate(model.classes_):
                proba_sum[:, cls] += proba[:, col_idx]

        return proba_sum / len(self.estimators_)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
