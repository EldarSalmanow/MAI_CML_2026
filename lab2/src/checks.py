import numpy as np
import pandas as pd
from sklearn import metrics as reference

from . import metrics


def check_metrics(y_val, model_scores, atol=1e-12):
    """Сверяет ручные примеры и прогнозы модели с эталонами sklearn."""
    y = np.array([1, 0, 1, 0])
    class_cases = {
        "Идеальный": (y, y, 1),
        "Полностью ошибочный": (y, 1 - y, 1),
        "Постоянный ноль": (y, np.zeros(4), 1),
        "Постоянная единица": (y, np.ones(4), 1),
        "Нет положительных меток": (np.zeros(4), y, 1),
        "Другая метка": (["да", "нет", "нет", "да"], ["да", "нет", "да", "да"], "нет"),
        "Прогноз модели": (y_val, model_scores >= 0.5, 1),
    }
    label_results = {}
    for name, (truth, pred, pos_label) in class_cases.items():
        options = dict(pos_label=pos_label, zero_division=0)
        own = [metrics.accuracy(truth, pred), metrics.precision(truth, pred, pos_label),
               metrics.recall(truth, pred, pos_label), metrics.f1_score(truth, pred, pos_label)]
        expected = [reference.accuracy_score(truth, pred), reference.precision_score(truth, pred, **options),
                    reference.recall_score(truth, pred, **options), reference.f1_score(truth, pred, **options)]
        np.testing.assert_allclose(own, expected, atol=atol, rtol=0, err_msg=name)
        label_results[name] = own

    curve_cases = {
        "Идеальный": (y, y, 1.0),
        "Обратный порядок": (y, 1 - y, 0.0),
        "Константа": (y, np.full(4, 0.5), 0.5),
        "Совпавшие оценки": (y, [0.9, 0.5, 0.5, 0.1], 0.875),
        "Ручной пример": (y, [0.9, 0.8, 0.7, 0.1], 0.75),
        "Прогноз модели": (y_val, model_scores, reference.roc_auc_score(y_val, model_scores)),
    }
    curve_results = {}
    for name, (truth, scores, roc_expected) in curve_cases.items():
        roc = metrics.roc_curve(truth, scores)
        pr = metrics.precision_recall_curve(truth, scores)
        roc_ref = reference.roc_curve(truth, scores, drop_intermediate=False)
        pr_ref = reference.precision_recall_curve(truth, scores, drop_intermediate=False)
        for own, expected in zip(roc + pr, roc_ref + pr_ref):
            np.testing.assert_allclose(own, expected, atol=atol, rtol=0, err_msg=name)
        roc_auc = metrics.roc_auc(truth, scores)
        pr_auc = metrics.pr_auc(truth, scores)
        np.testing.assert_allclose([roc_auc, pr_auc], [roc_expected, reference.auc(pr_ref[1], pr_ref[0])],
                                   atol=atol, rtol=0, err_msg=name)
        curve_results[name] = [roc_auc, pr_auc, reference.average_precision_score(truth, scores)]

    with np.testing.assert_raises(ValueError):
        metrics.roc_auc(np.zeros(4), y)
    np.testing.assert_allclose(curve_results["Ручной пример"][1:], [19 / 24, 5 / 6], atol=atol, rtol=0)
    labels = pd.DataFrame(label_results, index=["Accuracy", "Precision", "Recall", "F1"]).T
    curves = pd.DataFrame(curve_results, index=["ROC-AUC", "PR-AUC", "AP (sklearn)"]).T
    return labels, curves
