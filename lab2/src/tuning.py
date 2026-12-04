from time import perf_counter

import optuna
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score

from .metrics import roc_auc


def _score(model, X, y):
    return roc_auc(y, model.predict_proba(X)[:, 1])


def tune_model(model, X, y, splits, seed, baseline_score):
    """Использует одни и те же фолды и число конфигураций для трёх поисков."""
    budget = 12
    trees = (80, 200)
    depth = (2, 5)
    rate = (0.035, 0.15)
    grid = {
        "model__n_estimators": [trees[0], 140, trees[1]],
        "model__max_depth": depth,
        "model__learning_rate": rate,
    }
    distributions = {
        "model__n_estimators": randint(trees[0], trees[1] + 1),
        "model__max_depth": randint(depth[0], depth[1] + 1),
        "model__learning_rate": loguniform(*rate),
    }
    options = dict(scoring=_score, cv=splits, refit=False, error_score="raise")
    grid_search = GridSearchCV(model, grid, **options)
    random_search = RandomizedSearchCV(model, distributions, n_iter=budget, random_state=seed, **options)

    def objective(trial):
        params = {
            "model__n_estimators": trial.suggest_int("model__n_estimators", *trees),
            "model__max_depth": trial.suggest_int("model__max_depth", *depth),
            "model__learning_rate": trial.suggest_float("model__learning_rate", *rate, log=True),
        }
        candidate = clone(model).set_params(**params)
        return cross_val_score(candidate, X, y, cv=splits, scoring=_score, error_score="raise").mean()

    results = {"Исходная": (baseline_score, 1, 0.0, {})}
    for name, search in [("GridSearch", grid_search), ("RandomSearch", random_search)]:
        start = perf_counter()
        search.fit(X, y)
        count = len(search.cv_results_["params"])
        results[name] = (search.best_score_, count, perf_counter() - start, search.best_params_)

    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=4)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    start = perf_counter()
    study.optimize(objective, n_trials=budget)
    results["Optuna"] = (study.best_value, len(study.trials), perf_counter() - start, study.best_params)

    summary = pd.DataFrame.from_dict(results, orient="index", columns=[
        "ROC-AUC CV", "Конфигураций", "Поиск, с", "Параметры",
    ])
    summary["Параметры"] = summary["Параметры"].map(
        lambda params: {key.removeprefix("model__"): value for key, value in params.items()},
    )
    best = summary["ROC-AUC CV"].idxmax()
    return summary, best, clone(model).set_params(**results[best][3])
