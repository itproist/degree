"""Сглаживание предпочтений, двухскоростная модель, Softmax и факторизация."""

import random
from bisect import bisect_left
from collections import Counter, defaultdict
from math import exp, log

ALPHA = 10.0
SESSION_SHARE = 0.6
SOFTMAX = {"epochs": 32, "learning_rate": 0.25, "l2": 0.01}
FM = {"epochs": 35, "learning_rate": 0.035, "l2": 0.002, "rank": 4}


def sport_counts(known, bets, history, at):
    stop = bisect_left(bets, at, key=lambda bet: bet.at)
    global_counts = Counter(known[bet.event_id].sport for bet in bets[:stop] if bet.event_id in known)
    user_counts = Counter(known[bet.event_id].sport for bet in history if bet.event_id in known)
    return global_counts, user_counts


def sport_probabilities(known, bets, history, at, long_weights, session_weights):
    sports = sorted({card.sport for card in known.values()})
    global_counts, user_counts = sport_counts(known, bets, history, at)
    global_total = sum(global_counts.values()) + len(sports)
    user_total = sum(user_counts.values())
    long_total = sum(long_weights.values())
    short_total = sum(session_weights[sport] for sport in sports)
    probabilities = {}
    for sport in sports:
        prior = (global_counts[sport] + 1) / global_total
        bayes = (user_counts[sport] + ALPHA * prior) / (user_total + ALPHA)
        long = long_weights[sport] / long_total if long_total else prior
        short = session_weights[sport] / short_total if short_total else long
        probabilities[sport] = bayes, long, short
    return probabilities


def _features(candidate, context, *, profile=False):
    values = candidate.context_features if context else candidate.base_features
    encoded = {**{name: value / (1 + abs(value)) for name, value in values.items() if value},
               f"sport:{candidate.card.sport}": 1.0,
               f"tournament:{candidate.card.sport}:{candidate.card.tournament}": 1.0}
    if profile and candidate.profile is not None:
        encoded[f"profile:{candidate.profile}"] = 1.0
    return encoded


def fit_softmax(rows, *, context):
    groups = []
    for row in rows:
        vectors = [_features(candidate, context) for candidate in row.candidates]
        target = next(i for i, candidate in enumerate(row.candidates)
                      if candidate.card.event_id == row.query.target)
        groups.append((vectors, target))
    weights = defaultdict(float)
    for _ in range(SOFTMAX["epochs"]):
        gradient = defaultdict(float)
        for vectors, target in groups:
            scores = [_linear(vector, weights) for vector in vectors]
            maximum = max(scores)
            masses = [exp(score - maximum) for score in scores]
            total = sum(masses)
            for index, (vector, mass) in enumerate(zip(vectors, masses)):
                error = (index == target) - mass / total
                for feature, value in vector.items():
                    gradient[feature] += error * value
        for feature, update in gradient.items():
            weights[feature] += SOFTMAX["learning_rate"] * (
                update / len(groups) - SOFTMAX["l2"] * weights[feature]
            )
    return {"kind": "softmax", "context": context, "weights": dict(weights)}


def _linear(vector, weights):
    return sum(value * weights.get(feature, 0.0) for feature, value in vector.items())


def _factor_sums(vector, factors, rank):
    sums = [0.0] * rank
    squares = [0.0] * rank
    for feature, value in vector.items():
        for factor, weight in enumerate(factors.get(feature, ())):
            term = value * weight
            sums[factor] += term
            squares[factor] += term * term
    return sums, 0.5 * sum(total * total - square for total, square in zip(sums, squares))


def fit_fm(pairs, *, context, seed):
    vectors = [tuple(_features(candidate, context, profile=True) for candidate in pair) for pair in pairs]
    features = sorted({name for pair in vectors for vector in pair for name in vector})
    rng = random.Random(seed)
    weights = dict.fromkeys(features, 0.0)
    rank = FM["rank"]
    factors = {name: [rng.uniform(-0.08, 0.08) for _ in range(rank)] for name in features}
    for _ in range(FM["epochs"]):
        rng.shuffle(vectors)
        for positive, negative in vectors:
            sum_pos, cross_pos = _factor_sums(positive, factors, rank)
            sum_neg, cross_neg = _factor_sums(negative, factors, rank)
            margin = _linear(positive, weights) + cross_pos - _linear(negative, weights) - cross_neg
            error = 1 / (1 + exp(max(-40.0, min(40.0, margin))))
            for feature in sorted(positive.keys() | negative.keys()):
                plus, minus = positive.get(feature, 0.0), negative.get(feature, 0.0)
                weights[feature] += FM["learning_rate"] * (error * (plus - minus) - FM["l2"] * weights[feature])
                for d, value in enumerate(factors[feature]):
                    derivative = plus * (sum_pos[d] - value * plus) - minus * (sum_neg[d] - value * minus)
                    factors[feature][d] += FM["learning_rate"] * (error * derivative - FM["l2"] * value)
    return {"kind": "factorization_machine", "context": context, "weights": weights, "factors": factors,
            "rank": rank}


def score_parts(candidate, model):
    kind = model["kind"]
    if kind in {"bayes", "two_speed"}:
        if candidate.interest is None:
            raise ValueError("Для анализа интересов нужны вероятности по видам спорта")
        bayes, long, short = candidate.interest
        # A small calendar term orders matches of the same sport by proximity.
        calendar = 0.03 * candidate.base_features["near_start"]
        if kind == "bayes":
            return {"prior": bayes, "calendar": calendar}
        share = model["session_share"]
        if "evidence_scale" in model:
            evidence = candidate.session_evidence
            share *= evidence / (evidence + model["evidence_scale"])
        return {"long": (1 - share) * long, "session": share * short, "calendar": calendar}
    vector = _features(candidate, model["context"], profile=kind == "factorization_machine")
    parts = {"linear": _linear(vector, model["weights"])}
    if kind == "factorization_machine":
        _, parts["interactions"] = _factor_sums(vector, model["factors"], model["rank"])
    elif kind != "softmax":
        raise ValueError(f"Неизвестная аналитическая модель {kind}")
    return parts


def analytical_scores(candidates, model):
    scores = {candidate.card.event_id: sum(score_parts(candidate, model).values()) for candidate in candidates}
    if model["kind"] != "softmax" or not scores:
        return scores
    maximum = max(scores.values())
    masses = {event_id: exp(score - maximum) for event_id, score in scores.items()}
    total = sum(masses.values())
    return {event_id: mass / total for event_id, mass in masses.items()}
