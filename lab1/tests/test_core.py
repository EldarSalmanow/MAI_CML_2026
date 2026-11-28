"""Reference and numerical regression tests for the Lab 1 core."""


import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score as sklearn_r2_score,
)
from sklearn.preprocessing import MinMaxScaler as SklearnMinMaxScaler
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold as SklearnKFold
from sklearn.model_selection import LeaveOneOut as SklearnLeaveOneOut

from ..src.config import TARGET, ProjectConfig
from ..src.features import FeatureEngineer, scale_risk_features, training_weights
from ..src.metrics import mae, mape, mse, r2_score
from ..src.models import LinearRegressionCustom
from ..src.preprocessing import Imputer, MinMaxScaler, OutlierWinsorizer, ZScoreScaler
from ..src.validation import KFold, LeaveOneOut, cross_validate, k_fold_cv, leave_one_out_cv


@pytest.mark.parametrize(
    ("actual", "predicted"),
    [
        ([-5, 3, 8.5, 12], [-4.5, 2, 8, 15]),
        ([0, 3, -2], [1, 3, -1]),
        ([0.1, 0.1, 0.1], [0.1, 0.1, 0.1]),
        ([2, 2, 2], [2, 2, 3]),
    ],
)
def test_metrics_match_sklearn(actual, predicted):
    column = np.asarray(actual).reshape(-1, 1)
    for custom, reference in (
        (mse, mean_squared_error),
        (mae, mean_absolute_error),
        (mape, mean_absolute_percentage_error),
        (r2_score, sklearn_r2_score),
    ):
        assert np.allclose(custom(column, predicted), reference(column, predicted))


def test_metric_degenerate_cases():
    assert np.isnan(r2_score([1], [1]))
    assert r2_score([0.1, 0.1, 0.1], [0.1, 0.1, 0.3]) == 0.0
    assert np.allclose(mape([0, 1], [1, 2], eps=0.25), 2.5)
    with pytest.raises(ValueError, match="reshape"):
        mse([1, 2], [1])


@pytest.mark.parametrize(
    ("custom_class", "sklearn_class"),
    [(ZScoreScaler, StandardScaler), (MinMaxScaler, SklearnMinMaxScaler)],
)
def test_scalers_match_sklearn_on_train_and_new_rows(custom_class, sklearn_class):
    train = np.array([[8.0, 0.1, 1.0], [1.0, 0.1, -3.0], [4.0, 0.1, 17.0]])
    validation = np.array([[20.0, 2.1, 4.0], [-10.0, 0.1, 100.0]])
    custom, reference = custom_class(), sklearn_class()
    assert np.allclose(custom.fit_transform(train), reference.fit_transform(train))
    assert np.allclose(custom.transform(validation), reference.transform(validation))
    assert np.allclose(custom.transform(train), reference.transform(train))


def test_imputation_and_winsorization_only_use_train():
    train = np.array([[0, np.nan, np.inf], [10, np.inf, 3], [20, np.nan, 6], [30, -np.inf, 15]])
    validation = np.array([[-100, 50, np.nan], [100, np.nan, 100], [np.inf, np.inf, -5]])
    before = validation.copy()
    winsorizer = OutlierWinsorizer(0.25, 0.75).fit(train)
    assert np.allclose(winsorizer.lower, [7.5, -np.inf, 4.5])
    assert np.allclose(winsorizer.upper, [22.5, np.inf, 10.5])
    assert np.allclose(
        winsorizer.transform(validation),
        [[7.5, 50, np.nan], [22.5, np.nan, 10.5], [np.inf, np.inf, 4.5]],
        equal_nan=True,
    )
    for strategy, replacement in (("mean", 8), ("median", 6), ("constant", -1)):
        imputer = Imputer(strategy, fill_value=-1).fit(train)
        first_fill = -1 if strategy == "constant" else 15
        assert np.allclose(
            imputer.transform(validation),
            [[-100, 50, replacement], [100, -1, 100], [first_fill, -1, -5]],
        )
    assert np.allclose(validation, before, equal_nan=True)
    empty_column = np.array([[np.nan], [np.inf]])
    assert np.allclose(Imputer(fill_value=7).fit_transform(empty_column), [[7], [7]])
    assert np.allclose(OutlierWinsorizer().fit(empty_column).transform([[17]]), [[17]])


@pytest.fixture
def regression_data():
    rng = np.random.default_rng(1729)
    X = rng.normal(size=(384, 5)) + [8, -3, 10, 1, 4]
    y = X @ [2.0, -0.8, 0.35, 0.0, 0.1] - 23 + rng.normal(0, 0.08, len(X))
    return X, y


@pytest.mark.parametrize("method", ["analytical", "gd", "sgd"])
def test_linear_regression_matches_sklearn(
    method, regression_data,
):
    X, y = regression_data
    custom = LinearRegressionCustom(method=method, n_iters=1200, batch_size=24).fit(X, y)
    reference = LinearRegression().fit(X, y)
    tolerance = 2e-3 if method == "sgd" else 1e-7
    assert np.allclose(custom.coef_, reference.coef_, atol=tolerance, rtol=0)
    assert np.allclose(custom.predict(X), reference.predict(X), atol=5 * tolerance, rtol=0)
    assert np.allclose(custom.intercept_, reference.intercept_, atol=15 * tolerance, rtol=0)


def test_analytical_handles_singular_design(regression_data):
    X, y = regression_data
    X = np.column_stack((X, 2 * X[:, 1], np.full(len(X), 0.1)))
    ols = LinearRegressionCustom().fit(X, y)
    assert np.allclose(ols.predict(X), LinearRegression().fit(X, y).predict(X), atol=1e-9)
    assert np.allclose(ols.coef_[-1], 0.0, atol=1e-12)


@pytest.mark.parametrize("method", ["analytical", "gd", "sgd"])
def test_ridge_matches_sklearn(
    method, regression_data,
):
    X, y = regression_data
    reference = Ridge(alpha=11.0).fit(X, y)
    custom = LinearRegressionCustom(method=method, reg="l2", alpha=11.0, n_iters=1200).fit(X, y)
    tolerance = 2e-3 if method == "sgd" else 1e-7
    assert np.allclose(custom.coef_, reference.coef_, atol=tolerance, rtol=0)
    assert np.allclose(custom.predict(X), reference.predict(X), atol=5 * tolerance, rtol=0)


@pytest.mark.parametrize("method", ["gd", "sgd"])
@pytest.mark.parametrize("reg", ["l1", "elasticnet"])
def test_lasso_and_elasticnet_match_sklearn(
    method, reg, regression_data,
):
    X, y = regression_data
    alpha, ratio = 0.17, 0.65
    reference = (
        Lasso(alpha=alpha, tol=1e-12) if reg == "l1" else ElasticNet(alpha=alpha, l1_ratio=ratio, tol=1e-12)
    ).fit(X, y)
    custom = LinearRegressionCustom(
        method=method, reg=reg, alpha=alpha, l1_ratio=ratio, n_iters=1500, batch_size=48,
    ).fit(X, y)
    tolerance = 5e-3 if method == "sgd" else 1e-7
    assert np.allclose(custom.coef_, reference.coef_, atol=tolerance, rtol=0)
    assert np.allclose(custom.predict(X), reference.predict(X), atol=5 * tolerance, rtol=0)
    assert custom.coef_[3] == 0


@pytest.mark.parametrize("p", [0.5, 1.5, 3.0])
@pytest.mark.parametrize("method", ["gd", "sgd"])
def test_lp_gradient_and_target_shift_invariance(p, method):
    X = (2 + np.tile([-2.0, -1.0, 1.0, 2.0], 24)).reshape(-1, 1)
    y = -19 + 1.2 * X[:, 0]
    alpha = 15.0
    settings = dict(method=method, reg="lp", p=p, alpha=alpha, lr=0.7, n_iters=800, batch_size=len(X))
    custom = LinearRegressionCustom(**settings).fit(X, y)
    shifted = LinearRegressionCustom(**settings).fit(X, y + 300)
    weights = custom.coef_
    assert 0 < weights[0] < 1.2
    centered = X - X.mean(axis=0)
    gradient = centered.T @ (custom.predict(X) - y) / len(y)
    gradient += alpha / len(y) * weights * (weights**2 + 1e-12) ** (p / 2 - 1)
    assert np.allclose(gradient, 0, atol=1e-7)
    assert np.allclose(shifted.coef_, weights, atol=1e-8)
    assert np.allclose(shifted.intercept_, custom.intercept_ + 300, atol=1e-8)
    assert np.allclose(shifted.predict(X), custom.predict(X) + 300, atol=1e-8)


def test_nonquadratic_analytical_modes_require_gradient_solver(
    regression_data,
):
    X, y = regression_data
    for reg in ("l1", "elasticnet", "lp"):
        with pytest.raises(ValueError, match="quadratic"):
            LinearRegressionCustom(reg=reg, p=0.5).fit(X, y)
    quadratic = LinearRegressionCustom(reg="lp", p=2.0, alpha=11.0).fit(X, y)
    assert np.allclose(quadratic.predict(X), Ridge(alpha=11.0).fit(X, y).predict(X))


@pytest.mark.parametrize("method", ["analytical", "gd", "sgd"])
def test_bias_is_exempt_from_a_large_penalty(method):
    X = np.arange(10.0).reshape(-1, 1)
    y = np.full(len(X), 987.5)
    model = LinearRegressionCustom(method=method, reg="l2", alpha=1e8).fit(X, y)
    assert np.allclose(model.coef_, [0])
    assert model.intercept_ == 987.5
    assert np.allclose(model.predict(X), y)


@pytest.mark.parametrize("method", ["gd", "sgd"])
def test_gradient_fit_is_stable_with_unreasonable_learning_rate(method):
    X = np.arange(80, dtype=float).reshape(-1, 1) * 1e3
    y = 2e-3 * X[:, 0] + 73
    model = LinearRegressionCustom(method=method, lr=1e20, n_iters=500, batch_size=8).fit(X, y)
    assert np.allclose(model.predict(X), y, atol=1e-5)


def test_sgd_shuffles_batches_reproducibly(regression_data):
    X, y = regression_data
    settings = dict(method="sgd", n_iters=3, batch_size=16)
    first = LinearRegressionCustom(**settings, random_state=63).fit(X, y)
    repeated = LinearRegressionCustom(**settings, random_state=63).fit(X, y)
    other = LinearRegressionCustom(**settings, random_state=64).fit(X, y)
    assert np.array_equal(first.coef_, repeated.coef_)
    assert not np.allclose(first.coef_, other.coef_)


def test_k_fold_fits_a_fresh_transformer_on_training_rows_only():
    X = pd.DataFrame({"x": np.linspace(3, 12, 11), "z": np.arange(11) % 3}, index=np.arange(51, 62))
    y = np.arange(11, dtype=float) ** 1.5 + 2
    fitted_rows = []
    instances = []

    class RecordingScaler(ZScoreScaler):
        def fit(self, X_train):
            fitted_rows.append(X_train.index.to_numpy().copy())
            instances.append(self)
            return super().fit(X_train)

    def fit(X_train, y_train):
        scaler = RecordingScaler().fit(X_train)
        model = LinearRegressionCustom().fit(scaler.transform(X_train), y_train)
        return lambda X_val: model.predict(scaler.transform(X_val))

    predictions = k_fold_cv(X, y, fit, k=4, random_state=5)
    folds = np.array_split(np.random.default_rng(5).permutation(len(X)), 4)
    expected = np.empty_like(y)
    assert len({id(instance) for instance in instances}) == 4
    for i, valid in enumerate(folds):
        train = np.setdiff1d(np.arange(len(X)), valid)
        assert np.array_equal(np.sort(fitted_rows[i]), X.index[train].to_numpy())
        scaler = StandardScaler().fit(X.iloc[train])
        reference = LinearRegression().fit(scaler.transform(X.iloc[train]), y[train])
        expected[valid] = reference.predict(scaler.transform(X.iloc[valid]))
    np.testing.assert_allclose(predictions, expected, atol=1e-10)
    fit_ols = lambda X_train, y_train: LinearRegressionCustom().fit(X_train, y_train).predict
    np.testing.assert_allclose(k_fold_cv(X, y, fit_ols, k=4, random_state=5), expected, atol=1e-10)


@pytest.mark.parametrize("design", ["full_rank", "singular", "unit_leverage", "constant", "wide"])
def test_leave_one_out_matches_sklearn(design):
    rng = np.random.default_rng(8)
    X = 2 + rng.normal(size=(24, 3))
    y = 30 + X @ [2, -3, 4] + rng.normal(0, 1, len(X))
    if design == "singular":
        X = np.column_stack((X, X[:, 0] * 2, np.full(len(X), 0.1)))
    elif design == "unit_leverage":
        X = np.column_stack((X, np.arange(len(X)) == 0))
    elif design == "constant":
        X = np.full((len(X), 2), 0.1)
    elif design == "wide":
        X = rng.normal(size=(len(X), len(X) + 3))

    def fit(X_train, y_train):
        return LinearRegressionCustom().fit(X_train, y_train).predict

    predictions = leave_one_out_cv(X, y, fit)
    expected = np.empty_like(y)
    for train, val in SklearnLeaveOneOut().split(X):
        expected[val] = LinearRegression().fit(X[train], y[train]).predict(X[val])
    np.testing.assert_allclose(predictions, expected, atol=1e-8)


def test_grouped_cv_keeps_repeated_predictors_together():
    groups = np.tile(np.arange(5), 2)
    X = groups[:, None]

    def fit(X_train, y_train):
        seen = set(X_train[:, 0])
        def predict(X_val):
            assert seen.isdisjoint(X_val[:, 0])
            return X_val[:, 0]
        return predict

    predictions = k_fold_cv(X, groups, fit, k=5, groups=groups)
    np.testing.assert_array_equal(predictions, groups)


def test_weighted_analytical_ridge_matches_sklearn(
    regression_data,
):
    X, y = regression_data
    weights = np.linspace(0.0, 2.0, len(y))
    model = LinearRegressionCustom(reg="l2", alpha=7).fit(X, y, sample_weight=weights)
    reference = Ridge(alpha=7).fit(X, y, sample_weight=weights)
    np.testing.assert_allclose(model.predict(X), reference.predict(X), atol=1e-10)
    with pytest.raises(ValueError, match="nonnegative"):
        model.fit(X, y, sample_weight=-weights)


def test_prediction_ignores_index_id_and_target():
    config = ProjectConfig()
    raw = pd.read_csv(config.train_path)
    train = raw.loc[raw[TARGET].between(*config.target_bounds)].drop_duplicates().head(350)
    X, y = train.drop(columns=TARGET), train[TARGET].to_numpy()
    engineer = FeatureEngineer(config.features)
    features = engineer.fit_transform(X.iloc[:300])
    scaler = ZScoreScaler().fit(features)
    model = LinearRegressionCustom(reg="l2", alpha=config.ridge_alpha).fit(
        scale_risk_features(features, scaler, config.features.local_penalty),
        y[:300],
        sample_weight=training_weights(features, config.features),
    )

    def predict(frame):
        columns = engineer.transform(frame)
        return model.predict(scale_risk_features(columns, scaler, config.features.local_penalty))

    holdout = X.iloc[300:]
    expected = predict(holdout)
    actual = predict(holdout.assign(ID=-1, RiskScore=1e9).iloc[::-1])
    np.testing.assert_allclose(actual[::-1], expected)
    assert np.isfinite(expected).all()


@pytest.mark.parametrize("custom, reference", [
    (KFold(5, shuffle=False), SklearnKFold(5, shuffle=False)),
    (LeaveOneOut(), SklearnLeaveOneOut()),
])
def test_splitters_match_sklearn(custom, reference):
    X = np.zeros((23, 2))
    for actual, expected in zip(custom.split(X), reference.split(X), strict=True):
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])


def test_cross_validate_accepts_sklearn_estimators_and_custom_clones(regression_data):
    X, y = regression_data
    splits = KFold(5, shuffle=False)
    model = LinearRegressionCustom(reg="l2", alpha=11.)

    def fit(estimator, scaler, X_train, y_train):
        estimator.fit(scaler.fit_transform(X_train), y_train)
        return lambda X_val: estimator.predict(scaler.transform(X_val))

    custom = cross_validate(X, y, splits.split(X), lambda a, b: fit(clone(model), ZScoreScaler(), a, b))
    reference = cross_validate(X, y, splits.split(X), lambda a, b: fit(Ridge(alpha=11.), StandardScaler(), a, b))
    np.testing.assert_allclose(custom, reference, atol=1e-10)
    assert mse(y, custom) == pytest.approx(mse(y, reference))
