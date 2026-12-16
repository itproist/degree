"""Линейная модель с парной логистической функцией потерь."""

from math import exp


def fit_pairwise(feature_pairs, *, epochs, learning_rate, l2, excluded=(),
                 excluded_prefixes=()):
    features = {name for pair in feature_pairs for candidate in pair for name in candidate}
    names = sorted(name for name in features if name not in excluded
                   and not name.startswith(excluded_prefixes))
    differences = [
        tuple(positive.get(name, 0.0) - negative.get(name, 0.0) for name in names)
        for positive, negative in feature_pairs
    ]
    weights = [0.0] * len(names)
    for _ in range(epochs):
        gradient = [0.0] * len(names)
        for values in differences:
            margin = sum(weight * value for weight, value in zip(weights, values))
            factor = 1.0 / (1.0 + exp(max(-700.0, min(700.0, margin))))
            for index, value in enumerate(values):
                gradient[index] += factor * value
        weights = [weight + learning_rate * (update / len(differences) - l2 * weight)
                   for weight, update in zip(weights, gradient)]
    return dict(zip(names, weights))
