from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import BaggingClassifier as SklearnBagging
from sklearn.ensemble import GradientBoostingClassifier as SklearnBoosting
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .bagging import BaggingClassifier
from .boosting import GradientBoostingClassifier
from .metrics import classification_scores, f1_score, precision_recall_curve, roc_auc, roc_curve
from .preprocessing import CATEGORICAL, make_pipeline


def evaluate(model, X_train, y_train, X_val, y_val, **fit_params):
    """Замеряет обучение и прогнозирование отдельно от вычисления метрик."""
    start = perf_counter()
    model.fit(X_train, y_train, **fit_params)
    fit_time = perf_counter() - start
    start = perf_counter()
    scores = model.predict_proba(X_val)[:, 1]
    predict_time = perf_counter() - start
    quality = classification_scores(y_val, scores)
    quality["Обучение, с"] = fit_time
    quality["Прогноз, с"] = predict_time
    return quality, scores


def compare_bagging(X_train, y_train, X_val, y_val, seed):
    """Отдельно изменяет число деревьев и долю объектов в бутстрэп-выборке."""
    settings = dict(estimator=DecisionTreeClassifier(max_depth=5, min_samples_leaf=12),
                    max_features=0.8, random_state=seed)
    parameters = [(10, 0.6), (30, 0.6), (60, 0.6), (60, 0.4), (60, 1.0)]
    cases = [("Своя", BaggingClassifier(**settings, n_estimators=n, max_samples=fraction))
             for n, fraction in parameters]
    cases.append(("sklearn", SklearnBagging(**settings, n_estimators=60, max_samples=0.6,
                                            bootstrap=True, oob_score=True, n_jobs=1)))
    rows = []
    for name, model in cases:
        quality, _ = evaluate(model, X_train, y_train, X_val, y_val)
        oob_scores = model.oob_decision_function_[:, 1]
        covered = np.isfinite(oob_scores)
        y_oob = np.asarray(y_train)[covered]
        oob_auc = roc_auc(y_oob, oob_scores[covered]) if np.unique(y_oob).size == 2 else np.nan
        rows.append({
            "Реализация": name, "Деревья": model.n_estimators, "Доля объектов": model.max_samples,
            "ROC-AUC": quality["ROC-AUC"], "OOB Accuracy": model.oob_score_,
            "OOB ROC-AUC": oob_auc,
            "OOB-покрытие": covered.mean(), "Обучение, с": quality["Обучение, с"],
        })
    return pd.DataFrame(rows)


def compare_boosting(X_train, y_train, X_val, y_val, seed):
    """Сравнивает бустинг при фиксированном бюджете деревьев и с ранней остановкой."""
    baseline = dict(n_estimators=100, max_depth=3, learning_rate=0.1, subsample=0.8,
                    min_samples_leaf=15, random_state=seed)
    changes = [{}, {"max_depth": 2}, {"max_depth": 5}, {"learning_rate": 0.04},
               {"learning_rate": 0.2}, {"subsample": 0.5}, {"subsample": 1.0}]
    cases = [("Своя", GradientBoostingClassifier(**(baseline | change))) for change in changes]
    cases.append(("sklearn", SklearnBoosting(**baseline)))
    early = GradientBoostingClassifier(**(baseline | {"n_estimators": 300}), n_iter_no_change=20)
    cases.append(("Своя с ранней остановкой", early))
    rows = []
    for name, model in cases:
        fit_params = {"eval_set": (X_val, y_val)} if model is early else {}
        quality, scores = evaluate(model, X_train, y_train, X_val, y_val, **fit_params)
        rows.append({
            "Реализация": name, "Глубина": model.max_depth, "Темп": model.learning_rate,
            "Доля объектов": model.subsample, "Деревья": getattr(model, "best_iteration_", model.n_estimators),
            "ROC-AUC": quality["ROC-AUC"], "PR-AUC": quality["PR-AUC"],
            "Обучение, с": quality["Обучение, с"],
        })
    return pd.DataFrame(rows), early, scores


def plot_boosting_diagnostics(model, y_val, scores):
    _, axes = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
    axes[0].plot(model.train_loss_, label="Обучение")
    axes[0].plot(model.val_loss_, label="Валидация")
    axes[0].axvline(model.best_iteration_, color="gray", linestyle="--", label="Лучший шаг")
    axes[0].set(xlabel="Число деревьев", ylabel="Log loss")
    axes[0].legend()
    thresholds = np.linspace(0, 1, 101)
    f1 = [f1_score(y_val, scores >= threshold) for threshold in thresholds]
    axes[1].plot(thresholds, f1)
    axes[1].axvline(0.5, color="gray", linestyle="--")
    axes[1].set(xlabel="Порог вероятности", ylabel="F1-score")
    plt.show()


def plot_metric_curves(y_val, scores):
    fpr, tpr, _ = roc_curve(y_val, scores)
    precision, recall, _ = precision_recall_curve(y_val, scores)
    _, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    axes[0].plot(fpr, tpr)
    axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--")
    axes[0].set(xlabel="FPR", ylabel="TPR", title="ROC-кривая")
    axes[1].plot(recall, precision)
    axes[1].axhline(np.mean(y_val), color="gray", linestyle="--")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–Recall кривая")
    plt.show()


def library_models(seed):
    common = dict(n_estimators=140, learning_rate=0.08, max_depth=3, random_state=seed)
    return {
        "sklearn": make_pipeline(SklearnBoosting(**common)),
        "LightGBM": make_pipeline(LGBMClassifier(**common, n_jobs=1, verbosity=-1,
                                                   deterministic=True, force_col_wise=True)),
        "XGBoost": make_pipeline(XGBClassifier(**common, n_jobs=1, tree_method="hist",
                                                eval_metric="logloss")),
        "CatBoost": make_pipeline(CatBoostClassifier(
            **common, verbose=False, thread_count=1, allow_writing_files=False, cat_features=tuple(CATEGORICAL),
        ), native=True),
    }


def compare_libraries(models, X, y, splits):
    rows = []
    for name, model in models.items():
        for train, val in splits:
            quality, _ = evaluate(clone(model), X.iloc[train], y.iloc[train], X.iloc[val], y.iloc[val])
            rows.append({"Модель": name, **quality})
    summary = pd.DataFrame(rows).groupby("Модель").agg(["mean", "std"])
    return summary.sort_values(("ROC-AUC", "mean"), ascending=False)
