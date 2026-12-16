"""PairLogit с градиентным бустингом по неглубоким деревьям решений."""

from bisect import bisect_right
from math import exp


TREE_PARAMETERS = {"iterations": 24, "depth": 2, "learning_rate": 0.15,
                   "l2": 1.0, "max_bins": 8, "min_leaf": 8}


def _thresholds(values, max_bins):
    unique = sorted(set(values))
    count = min(max_bins, len(unique))
    if count < 2:
        return []
    return [unique[index * len(unique) // count] for index in range(1, count)]


def _grow(rows, features, gradients, hessians, depth, l2, min_leaf):
    gradient = sum(gradients[row] for row in rows)
    hessian = sum(hessians[row] for row in rows)
    value = gradient / (hessian + l2)
    if not depth or len(rows) < 2 * min_leaf:
        return value

    best_gain = 0.0
    split = None
    parent = gradient * value
    for name, thresholds, bins in features:
        counts = [0] * (len(thresholds) + 1)
        sums = [0.0] * len(counts)
        curvature = [0.0] * len(counts)
        for row in rows:
            bucket = bins[row]
            counts[bucket] += 1
            sums[bucket] += gradients[row]
            curvature[bucket] += hessians[row]
        left_count, left_gradient, left_hessian = 0, 0.0, 0.0
        for bucket, threshold in enumerate(thresholds):
            left_count += counts[bucket]
            left_gradient += sums[bucket]
            left_hessian += curvature[bucket]
            if min(left_count, len(rows) - left_count) < min_leaf:
                continue
            right_gradient = gradient - left_gradient
            gain = (left_gradient ** 2 / (left_hessian + l2)
                    + right_gradient ** 2 / (hessian - left_hessian + l2) - parent)
            if gain > best_gain + 1e-12:
                best_gain, split = gain, (name, threshold, bucket, bins)
    if split is None:
        return value
    name, threshold, bucket, bins = split
    left, right = [], []
    for row in rows:
        (left if bins[row] <= bucket else right).append(row)
    return [name, threshold, _grow(left, features, gradients, hessians, depth - 1, l2, min_leaf),
            _grow(right, features, gradients, hessians, depth - 1, l2, min_leaf)]


def _leaf(tree, features):
    while isinstance(tree, list):
        name, threshold, left, right = tree
        tree = left if features.get(name, 0.0) < threshold else right
    return tree


def fit_trees(pairs, feature_set, *, iterations, depth, learning_rate, l2, max_bins, min_leaf, excluded=()):
    ids, vectors, indexed_pairs = {}, [], []
    for pair in pairs:
        indices = []
        for candidate in pair:
            key = id(candidate)
            if key not in ids:
                ids[key] = len(vectors)
                vectors.append(getattr(candidate, feature_set))
            indices.append(ids[key])
        indexed_pairs.append(indices)
    columns = []
    for name in sorted({name for row in vectors for name in row}):
        if name.startswith(excluded):
            continue
        values = [row.get(name, 0.0) for row in vectors]
        thresholds = _thresholds(values, max_bins)
        if thresholds:
            columns.append((name, thresholds, [bisect_right(thresholds, value) for value in values]))

    rows = range(len(vectors))
    scores = [0.0] * len(rows)
    trees = []
    for _ in range(iterations):
        gradient = [0.0] * len(rows)
        hessian = [0.0] * len(rows)
        for positive, negative in indexed_pairs:
            margin = max(-40.0, min(40.0, scores[positive] - scores[negative]))
            step = 1 / (1 + exp(margin))
            weight = step * (1 - step)
            gradient[positive] += step
            gradient[negative] -= step
            hessian[positive] += weight
            hessian[negative] += weight
        tree = _grow(rows, columns, gradient, hessian, depth, l2, min_leaf)
        if not isinstance(tree, list):
            break
        trees.append(tree)
        for row in rows:
            scores[row] += learning_rate * _leaf(tree, vectors[row])
    return {"kind": "pairlogit_trees", "features": feature_set, "learning_rate": learning_rate, "trees": trees}


def tree_scores(candidates, model):
    if model["kind"] != "pairlogit_trees":
        raise ValueError(f"Неизвестный тип модели {model['kind']}")
    return {item.card.event_id: model["learning_rate"] * sum(
        _leaf(tree, getattr(item, model["features"])) for tree in model["trees"]
    ) for item in candidates}
