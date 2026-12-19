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

    return 2 * p * r / (p + r)


def _sorted_tp_fp(y_true, y_score, pos_label=1):
    scores = np.asarray(y_score, dtype=float)
    order = np.argsort(scores, kind="stable")[::-1]
    scores = scores[order]

    y_sorted = (np.asarray(y_true) == pos_label)[order]

    distinct = np.where(scores[:-1] != scores[1:])[0]
    ends = np.append(distinct, len(scores) - 1)

    tp = np.cumsum(y_sorted)[ends]
    fp = (ends + 1) - tp

    return tp, fp, scores[ends]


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
