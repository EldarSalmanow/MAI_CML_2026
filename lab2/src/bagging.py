from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.tree import DecisionTreeClassifier

from .metrics import accuracy


class BaggingClassifier(ClassifierMixin, BaseEstimator):
    """Усредняет вероятности независимых классификаторов на бутстрэп-выборках."""

    def __init__(self, estimator=None, n_estimators=50, max_samples=1.0,
                 max_features=1.0, random_state=None):
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X)
        n_rows, self.n_features_in_ = X.shape
        sample_size = self.max_samples
        if not isinstance(sample_size, Integral):
            sample_size = max(1, int(sample_size * n_rows))
        feature_size = self.max_features
        if not isinstance(feature_size, Integral):
            feature_size = max(1, int(feature_size * self.n_features_in_))
        base = DecisionTreeClassifier() if self.estimator is None else self.estimator
        rng = np.random.default_rng(self.random_state)
        self.classes_, encoded = np.unique(y, return_inverse=True)
        self.estimators_, self.estimators_features_ = [], []
        oob_sum = np.zeros((n_rows, len(self.classes_)))
        self.oob_counts_ = np.zeros(n_rows, dtype=int)

        for _ in range(self.n_estimators):
            rows = rng.integers(n_rows, size=sample_size)
            features = rng.choice(self.n_features_in_, size=feature_size, replace=False)
            model = clone(base)
            for param in model.get_params():
                if param == "random_state" or param.endswith("__random_state"):
                    model.set_params(**{param: int(rng.integers(2**31 - 1))})
            model.fit(X[np.ix_(rows, features)], encoded[rows])
            self.estimators_.append(model)
            self.estimators_features_.append(features)

            oob = np.flatnonzero(np.bincount(rows, minlength=n_rows) == 0)
            if oob.size:
                # Бутстрэп-выборка может содержать только часть классов.
                oob_sum[np.ix_(oob, model.classes_)] += model.predict_proba(X[np.ix_(oob, features)])
                self.oob_counts_[oob] += 1

        covered = self.oob_counts_ > 0
        self.oob_coverage_ = float(covered.mean())
        self.oob_decision_function_ = np.full_like(oob_sum, np.nan)
        self.oob_decision_function_[covered] = oob_sum[covered] / self.oob_counts_[covered, None]
        self.oob_score_ = np.nan
        if covered.any():
            predictions = self.oob_decision_function_[covered].argmax(axis=1)
            self.oob_score_ = accuracy(encoded[covered], predictions)
        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        probabilities = np.zeros((len(X), len(self.classes_)))
        for model, features in zip(self.estimators_, self.estimators_features_):
            probabilities[:, model.classes_] += model.predict_proba(X[:, features])
        return probabilities / len(self.estimators_)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
