import numpy as np
from collections import Counter


def find_best_split(feature_vector, target_vector):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    # ╰( ͡° ͜ʖ ͡° )つ──☆*:・ﾟ
    order = np.argsort(feature_vector)
    values = np.asarray(feature_vector, dtype=float)[order]
    targets = np.asarray(target_vector)[order]
    cuts = np.flatnonzero(values[:-1] != values[1:])
    lower, upper = values[cuts], values[cuts + 1]
    thresholds = lower / 2 + upper / 2
    thresholds = np.where(thresholds > lower, thresholds, upper)
    if len(thresholds) == 0:
        return thresholds, np.array([]), None, None

    positives = np.cumsum(targets == targets[0])
    left_size = cuts + 1
    right_size = len(values) - left_size
    left_pos = positives[cuts]
    right_pos = positives[-1] - left_pos
    left_gini = left_pos * (left_size - left_pos) / left_size
    right_gini = right_pos * (right_size - right_pos) / right_size
    ginis = -2 * (left_gini + right_gini) / len(values)

    best = np.flatnonzero(np.isclose(ginis, ginis.max(), rtol=0, atol=1e-15))[0]
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree:
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0, min_samples=(2, 1)):
        if depth == 0:
            node.clear()
            limits = (self._min_samples_split or 2, self._min_samples_leaf or 1)
            min_samples = tuple(
                int(np.ceil(limit * len(sub_y))) if isinstance(limit, float) else limit
                for limit in limits
            )
        min_split, min_leaf = min_samples

        if np.all(sub_y == sub_y[0]):
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return
        if len(sub_y) < min_split or (self._max_depth is not None and depth >= self._max_depth):
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature].astype(float)
            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                sorted_categories = sorted(counts, key=lambda category: clicks[category] / counts[category])
                categories_map = {category: i for i, category in enumerate(sorted_categories)}
                feature_vector = np.array([categories_map[value] for value in sub_X[:, feature]])
            else:
                raise ValueError

            thresholds, ginis, threshold, gini = find_best_split(feature_vector, sub_y)
            if threshold is None:
                continue
            if min_leaf > 1:
                left_sizes = np.searchsorted(np.sort(feature_vector), thresholds)
                valid = (left_sizes >= min_leaf) & (len(sub_y) - left_sizes >= min_leaf)
                if not np.any(valid):
                    continue
                thresholds, ginis = thresholds[valid], ginis[valid]
                best = np.flatnonzero(np.isclose(ginis, ginis.max(), rtol=0, atol=1e-15))[0]
                threshold, gini = thresholds[best], ginis[best]

            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold

                if feature_type == "real":
                    threshold_best = threshold
                elif feature_type == "categorical":
                    threshold_best = [category for category, code in categories_map.items() if code < threshold]

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        node["type"] = "nonterminal"

        node["feature_split"] = feature_best
        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self._feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1, min_samples)
        self._fit_node(sub_X[~split], sub_y[~split], node["right_child"], depth + 1, min_samples)

    def _predict_node(self, x, node):
        # ╰( ͡° ͜ʖ ͡° )つ──☆*:・ﾟ
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]
        if self._feature_types[feature] == "real":
            go_left = float(x[feature]) < node["threshold"]
        else:
            go_left = x[feature] in node["categories_split"]
        return self._predict_node(x, node["left_child"] if go_left else node["right_child"])

    def fit(self, X, y):
        self._fit_node(X, y, self._tree)

    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)
