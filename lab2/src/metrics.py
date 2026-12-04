import numpy as np


def accuracy(y_true, y_pred) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def precision(y_true, y_pred, pos_label=1) -> float:
    """Возвращает 0, если модель не предсказала ни одного положительного класса."""
    predicted = np.asarray(y_pred) == pos_label
    return float(np.mean(np.asarray(y_true)[predicted] == pos_label)) if predicted.any() else 0.0


def recall(y_true, y_pred, pos_label=1) -> float:
    """Возвращает 0, если в разметке нет положительных объектов."""
    positive = np.asarray(y_true) == pos_label
    return float(np.mean(np.asarray(y_pred)[positive] == pos_label)) if positive.any() else 0.0


def f1_score(y_true, y_pred, pos_label=1) -> float:
    p = precision(y_true, y_pred, pos_label)
    r = recall(y_true, y_pred, pos_label)
    return 2 * p * r / (p + r) if p + r else 0.0


def roc_curve(y_true, y_score, pos_label=1):
    """Возвращает FPR, TPR и убывающие пороги, включая начальный +inf."""
    order = np.argsort(y_score)[::-1]
    scores = np.asarray(y_score)[order]
    positive = np.asarray(y_true)[order] == pos_label
    # Берём последнюю строку каждой группы объектов с одинаковой оценкой.
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
    tp = np.cumsum(positive)[ends]
    fp = ends + 1 - tp
    if tp[-1] == 0 or fp[-1] == 0:
        raise ValueError("ROC-кривая определена только при наличии обоих классов.")
    return np.r_[0, fp / fp[-1]], np.r_[0, tp / tp[-1]], np.r_[np.inf, scores[ends]]


def roc_auc(y_true, y_score, pos_label=1) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score, pos_label)
    return float(np.trapezoid(tpr, fpr))


def precision_recall_curve(y_true, y_score, pos_label=1):
    """Возвращает precision, убывающий recall и возрастающие пороги."""
    order = np.argsort(y_score)[::-1]
    scores = np.asarray(y_score)[order]
    positive = np.asarray(y_true)[order] == pos_label
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
    tp = np.cumsum(positive)[ends]
    p = tp / (ends + 1)
    r = tp / tp[-1] if tp[-1] else np.ones_like(p)
    return np.r_[p[::-1], 1], np.r_[r[::-1], 0], scores[ends][::-1]


def pr_auc(y_true, y_score, pos_label=1) -> float:
    """Интегрирует PR-кривую трапециями. Без положительных объектов AUC не определена."""
    p, r, _ = precision_recall_curve(y_true, y_score, pos_label)
    return float(np.trapezoid(p[::-1], r[::-1])) if p[0] else np.nan


def classification_scores(y_true, y_score, threshold=0.5) -> dict[str, float]:
    predictions = np.asarray(y_score) >= threshold
    return {
        "ROC-AUC": roc_auc(y_true, y_score),
        "PR-AUC": pr_auc(y_true, y_score),
        "Accuracy": accuracy(y_true, predictions),
        "Precision": precision(y_true, predictions),
        "Recall": recall(y_true, predictions),
        "F1": f1_score(y_true, predictions),
    }
