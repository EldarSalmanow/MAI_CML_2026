import numpy as np


def accuracy(y_true, y_pred) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def precision(y_true, y_pred, pos_label=1, zero_division: float = 0.0) -> float:
    pred_pos = np.asarray(y_pred) == pos_label

    if not pred_pos.any():
        return float(zero_division)

    return float(np.mean(np.asarray(y_true)[pred_pos] == pos_label))


def recall(y_true, y_pred, pos_label=1, zero_division: float = 0.0) -> float:
    true_pos = np.asarray(y_true) == pos_label

    if not true_pos.any():
        return float(zero_division)

    return float(np.mean(np.asarray(y_pred)[true_pos] == pos_label))


def f1_score(y_true, y_pred, pos_label=1, zero_division: float = 0.0) -> float:
    p = precision(y_true, y_pred, pos_label, zero_division)
    r = recall(y_true, y_pred, pos_label, zero_division)

    if p + r == 0.0:
        return 0.0

    # return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    return 2 * p * r / (p + r)


def _sorted_tp_fp(y_true, y_score, pos_label=1):
    scores = np.asarray(y_score, dtype=float)
    order = np.argsort(scores)[::-1]
    scores = scores[order]
    y_sorted = (np.asarray(y_true) == pos_label)[order]

    # Берём последний индекс каждой группы с одинаковым скором (обработка ties)
    distinct = np.where(scores[:-1] != scores[1:])[0]
    ends = np.append(distinct, len(scores) - 1)

    tp = np.cumsum(y_sorted)[ends]
    fp = (ends + 1) - tp
    return tp, fp, scores[ends]

    # """Сортирует скоры по убыванию и группирует совпадающие значения (O(l log l))."""
    # y_score = np.asarray(y_score, dtype=float)
    # order = np.argsort(-y_score, kind="mergesort")
    # scores = y_score[order]
    # y_pos = (np.asarray(y_true)[order] == pos_label).astype(int)
    #
    # # Индексы последних элементов в каждой группе одинаковых прогнозов
    # group_ends = np.append(np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1)
    # tp = np.cumsum(y_pos)[group_ends]
    # fp = (group_ends + 1) - tp
    # return tp, fp, scores[group_ends]


def roc_curve(y_true, y_score, pos_label=1):
    tp, fp, thresholds = _sorted_tp_fp(y_true, y_score, pos_label)

    if tp[-1] == 0 or fp[-1] == 0:
        raise ValueError("ROC-кривая не определена: в y_true только один класс.")

    fpr = np.concatenate(([0.0], fp / fp[-1]))
    tpr = np.concatenate(([0.0], tp / tp[-1]))

    return fpr, tpr, np.concatenate(([np.inf], thresholds))


def roc_auc(y_true, y_score, pos_label=1) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score, pos_label)

    return float(np.trapezoid(tpr, fpr))


def precision_recall_curve(y_true, y_score, pos_label=1):
    tp, fp, thresholds = _sorted_tp_fp(y_true, y_score, pos_label)

    p = tp / (tp + fp)
    r = tp / tp[-1] if tp[-1] > 0 else np.ones_like(p)

    return np.append(p[::-1], 1.0), np.append(r[::-1], 0.0), thresholds[::-1]


def pr_auc(y_true, y_score, pos_label=1) -> float:
    if not np.any(np.asarray(y_true) == pos_label):
        return float("nan")

    p, r, _ = precision_recall_curve(y_true, y_score, pos_label)

    return float(np.trapezoid(p[::-1], r[::-1]))


# def classification_scores(y_true, y_score, threshold=0.5) -> dict[str, float]:
#     predictions = np.asarray(y_score) >= threshold
#
#     return {
#         "ROC-AUC": roc_auc(y_true, y_score),
#         "PR-AUC": pr_auc(y_true, y_score),
#         "Accuracy": accuracy(y_true, predictions),
#         "Precision": precision(y_true, predictions),
#         "Recall": recall(y_true, predictions),
#         "F1": f1_score(y_true, predictions),
#     }

# import numpy as np
#
#
# def accuracy(y_true, y_pred) -> float:
#     return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))
#
#
# def precision(y_true, y_pred, pos_label=1) -> float:
#     """Возвращает 0, если модель не предсказала ни одного положительного класса."""
#     predicted = np.asarray(y_pred) == pos_label
#     return float(np.mean(np.asarray(y_true)[predicted] == pos_label)) if predicted.any() else 0.0
#
#
# def recall(y_true, y_pred, pos_label=1) -> float:
#     """Возвращает 0, если в разметке нет положительных объектов."""
#     positive = np.asarray(y_true) == pos_label
#     return float(np.mean(np.asarray(y_pred)[positive] == pos_label)) if positive.any() else 0.0
#
#
# def f1_score(y_true, y_pred, pos_label=1) -> float:
#     p = precision(y_true, y_pred, pos_label)
#     r = recall(y_true, y_pred, pos_label)
#     return 2 * p * r / (p + r) if p + r else 0.0
#
#
# def roc_curve(y_true, y_score, pos_label=1):
#     """Возвращает FPR, TPR и убывающие пороги, включая начальный +inf."""
#     order = np.argsort(y_score)[::-1]
#     scores = np.asarray(y_score)[order]
#     positive = np.asarray(y_true)[order] == pos_label
#     # Берём последнюю строку каждой группы объектов с одинаковой оценкой.
#     ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
#     tp = np.cumsum(positive)[ends]
#     fp = ends + 1 - tp
#     if tp[-1] == 0 or fp[-1] == 0:
#         raise ValueError("ROC-кривая определена только при наличии обоих классов.")
#     return np.r_[0, fp / fp[-1]], np.r_[0, tp / tp[-1]], np.r_[np.inf, scores[ends]]
#
#
# def roc_auc(y_true, y_score, pos_label=1) -> float:
#     fpr, tpr, _ = roc_curve(y_true, y_score, pos_label)
#     return float(np.trapezoid(tpr, fpr))
#
#
# def precision_recall_curve(y_true, y_score, pos_label=1):
#     """Возвращает precision, убывающий recall и возрастающие пороги."""
#     order = np.argsort(y_score)[::-1]
#     scores = np.asarray(y_score)[order]
#     positive = np.asarray(y_true)[order] == pos_label
#     ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
#     tp = np.cumsum(positive)[ends]
#     p = tp / (ends + 1)
#     r = tp / tp[-1] if tp[-1] else np.ones_like(p)
#     return np.r_[p[::-1], 1], np.r_[r[::-1], 0], scores[ends][::-1]
#
#
# def pr_auc(y_true, y_score, pos_label=1) -> float:
#     """Интегрирует PR-кривую трапециями. Без положительных объектов AUC не определена."""
#     p, r, _ = precision_recall_curve(y_true, y_score, pos_label)
#     return float(np.trapezoid(p[::-1], r[::-1])) if p[0] else np.nan
#
#
# def classification_scores(y_true, y_score, threshold=0.5) -> dict[str, float]:
#     predictions = np.asarray(y_score) >= threshold
#     return {
#         "ROC-AUC": roc_auc(y_true, y_score),
#         "PR-AUC": pr_auc(y_true, y_score),
#         "Accuracy": accuracy(y_true, predictions),
#         "Precision": precision(y_true, predictions),
#         "Recall": recall(y_true, predictions),
#         "F1": f1_score(y_true, predictions),
#     }
