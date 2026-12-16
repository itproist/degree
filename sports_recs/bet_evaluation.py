"""Хронологическая оценка выдачи по подтверждённым ставкам."""

import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import timedelta
from statistics import mean, quantiles

from .bet_data import ConfirmedBet
from .bet_ranking import (
    CONTEXT_GROUPS, REFERENCE, RULES, TOP_K, BetIndex, build_features, recommend, recorded_positions,
)
from .pairwise import fit_pairwise
from .ranking import Candidate, RankingRequest, catalog_snapshot
from .tree_ranker import TREE_PARAMETERS, fit_trees


MIN_WEEKLY_BETS = 101
MIN_SPORTS = 2
HALF_LIVES = (7, 30, 60)
REGULARIZATION = (0.01, 0.1)
TRAINING = {"epochs": 20, "learning_rate": 0.2}
MAX_ALTERNATIVES = 8
PRIMARY = ("context_pairwise", "history_pairwise")
DEPTHS = (1, 3, TOP_K, 10)


@dataclass(frozen=True)
class LabeledQuery:
    request_id: str
    request: RankingRequest
    target: str
    line_order: tuple[str, ...] = ()
    target_bet: ConfirmedBet | None = None


@dataclass(frozen=True)
class Example:
    query: LabeledQuery
    candidates: tuple[Candidate, ...]


def _cohort(data, index):
    cards, excluded = catalog_snapshot(data.versions, data.test_start)
    sports = {card.event_id: card.sport for card in cards}
    sports.update((item.card.event_id, item.card.sport) for item in excluded)
    start = data.test_start - timedelta(days=7)
    cohort = set()
    for user in index.by_user:
        week = [bet for bet in index.before(user, data.test_start) if bet.at >= start]
        disciplines = {sports[bet.event_id] for bet in week if bet.event_id in sports}
        if len(week) >= MIN_WEEKLY_BETS and len(disciplines) >= MIN_SPORTS:
            cohort.add(user)
    return cohort


def _label(data, index, cohort, window):
    periods = (("train", data.validation_start), ("validation", data.test_start), ("test", data.end))
    logs = sorted(data.requests, key=lambda query: (query.ranking.at, query.request_id))
    next_query = {}
    next_by_user = {}
    for query in reversed(logs):
        request = query.ranking
        if request.user_id in next_by_user:
            next_query[query.request_id] = next_by_user[request.user_id]
        next_by_user[request.user_id] = request.at
    labels = {name: Counter() for name, _ in periods}
    rows = {name: [] for name, _ in periods}
    for query in logs:
        request = query.ranking
        period, boundary = next((name, stop) for name, stop in periods if request.at < stop)
        counts = labels[period]
        counts["requests"] += 1
        if period == "test" and request.user_id not in cohort:
            counts["outside_cohort"] += 1
            continue
        requested_stop = request.at + window
        if query.request_id in next_query:
            requested_stop = min(requested_stop, next_query[query.request_id])
        stop = min(requested_stop, boundary)
        bet = index.next_bet(request.user_id, request.at, stop)
        if bet is None:
            key = "incomplete_window" if boundary < requested_stop else "no_bet"
            counts[key] += 1
            continue
        rows[period].append(LabeledQuery(query.request_id, request, bet.event_id, query.line_order, bet))
    return rows, labels


def _examples(rows, data, index, half_life, *, analysis=False):
    examples = []
    for row in rows:
        candidates = build_features(data.versions, row.request, index, half_life, analysis=analysis)
        if any(candidate.card.event_id == row.target for candidate in candidates):
            examples.append(Example(row, candidates))
    return examples


def _pairs(examples, seed):
    rng = random.Random(seed)
    pairs = []
    for row in examples:
        by_id = {candidate.card.event_id: candidate for candidate in row.candidates}
        target = by_id.pop(row.query.target)
        pool = tuple(by_id.values())
        alternatives = rng.sample(pool, min(MAX_ALTERNATIVES, len(pool)))
        pairs.extend((target, other) for other in alternatives)
    return pairs


def _fit(pairs, feature_set, l2, excluded=()):
    return (feature_set, fit_pairwise(
        [(getattr(positive, feature_set), getattr(negative, feature_set))
         for positive, negative in pairs],
        **TRAINING, l2=l2, excluded=excluded, excluded_prefixes=excluded,
    ))


def score_examples(rows, models, *, limit=TOP_K):
    scored = []
    recommendations = defaultdict(set)
    for row in rows:
        orders = recommend(row.candidates, models, limit=limit, line_order=row.query.line_order)
        for name, order in orders.items():
            recommendations[name].update(item.card.event_id for item in order[:TOP_K])
        positions = {
            name: next((item.position for item in order if item.card.event_id == row.query.target), None)
            for name, order in orders.items()
        }
        scored.append((row, positions))
    return scored, recommendations


def _value(position, limit=TOP_K):
    return (1.0, 1 / position) if position is not None and position <= limit else (0.0, 0.0)


def ranking_metrics(scored, method):
    values = [_value(positions[method]) for _, positions in scored]
    return {
        "queries": len(values),
        "hit_rate_at_5": mean(hit for hit, _ in values) if values else None,
        "mrr_at_5": mean(rr for _, rr in values) if values else None,
    }


def _bootstrap(scored, method, baseline, seed, samples):
    by_user = defaultdict(list)
    for row, positions in scored:
        user = row.query.request.user_id
        hit, rr = _value(positions[method])
        base_hit, base_rr = _value(positions[baseline])
        by_user[user].append((hit - base_hit, rr - base_rr))
    groups = [(sum(hit for hit, _ in values), sum(rr for _, rr in values), len(values))
              for values in by_user.values()]
    interval = [None, None]
    if len(groups) > 1:
        rng = random.Random(seed)
        simulation = [[], []]
        for _ in range(samples):
            sample = rng.choices(groups, k=len(groups))
            count = sum(group[2] for group in sample)
            for index in range(2):
                simulation[index].append(sum(group[index] for group in sample) / count)
        cutoffs = [quantiles(values, n=40, method="inclusive") for values in simulation]
        interval = [(values[0], values[38]) for values in cutoffs]
    count = len(scored)
    return {
        "users": len(groups),
        "queries": count,
        "hit_rate_difference": sum(group[0] for group in groups) / count if count else None,
        "mrr_difference": sum(group[1] for group in groups) / count if count else None,
        "hit_rate_ci95": interval[0],
        "mrr_ci95": interval[1],
    }


def _slices(scored, method, baseline):
    segments = defaultdict(list)
    for row, positions in scored:
        request = row.query.request
        target = next(item.card for item in row.candidates if item.card.event_id == row.query.target)
        segments["sport", target.sport].append((row, positions))
        segments["tournament", f"{target.sport} / {target.tournament}"].append((row, positions))
        segments["actions", "yes" if any(action.at < request.at and action.sport
                                         for action in request.actions) else "no"].append((row, positions))
        segments["date_utc", request.at.date().isoformat()].append((row, positions))
    return [{"dimension": kind, "value": name, "context": ranking_metrics(rows, method),
             "history": ranking_metrics(rows, baseline)}
            for (kind, name), rows in sorted(segments.items())]


def _example(scored, models, *, comparison=PRIMARY, direction=1):
    method, baseline = comparison
    if not scored:
        return None
    def margin(item):
        positions = item[1]
        return direction * (_value(positions[method])[1] - _value(positions[baseline])[1])

    best = max(scored, key=margin)
    if margin(best) <= 0:
        return None
    row, positions = best
    return {
        "request": row.query.request_id,
        "target": next(item.card.title for item in row.candidates
                       if item.card.event_id == row.query.target),
        "target_top_5_positions": {name: rank if _value(rank)[0] else None
                                   for name, rank in positions.items()},
        "top_5": {name: [{"title": item.card.title, "score": item.score} for item in order]
                  for name, order in recommend(row.candidates, models, line_order=row.query.line_order).items()},
    }


def _depth_analysis(scored, labeled_targets):
    method, baseline = PRIMARY
    available = len(scored)
    return {
        "observed_targets": labeled_targets,
        "available_targets": available,
        "target_recall": available / labeled_targets if labeled_targets else None,
        "depths": [{
            "k": k,
            "history_hits": sum(1 for _, positions in scored if _value(positions[baseline], k)[0]),
            "context_hits": sum(1 for _, positions in scored if _value(positions[method], k)[0]),
        } for k in DEPTHS],
    }


def reference_distribution(rows):
    counts = dict.fromkeys(("recorded_order", "popularity_distinguishes", "start_time_tiebreak"), 0)
    for row in rows:
        if recorded_positions(row.candidates, row.query.line_order):
            counts["recorded_order"] += 1
        elif len({item.base_features["popularity"] for item in row.candidates}) > 1:
            counts["popularity_distinguishes"] += 1
        else:
            counts["start_time_tiebreak"] += 1
    return counts


def evaluate(data, *, seed, bootstrap_samples, window_minutes, source, trees=False, analysis=False):
    index = BetIndex(data.bets)
    cohort = _cohort(data, index)
    rows, counts = _label(data, index, cohort, timedelta(minutes=window_minutes))

    grid = []
    variants = {}
    for half_life in HALF_LIVES:
        train = _examples(rows["train"], data, index, half_life)
        validation = _examples(rows["validation"], data, index, half_life)
        pairs = _pairs(train, seed)
        if not pairs or not validation:
            raise ValueError("Для обучения нужны пары событий, а для настройки — доступные целевые события")
        for l2 in REGULARIZATION:
            model = _fit(pairs, "base_features", l2)
            scores, _ = score_examples(validation, {"history_pairwise": model})
            metric = ranking_metrics(scores, "history_pairwise")
            grid.append({"half_life_days": half_life, "l2": l2, **metric})
        variants[half_life] = (train, validation, pairs)

    choice = max(grid, key=lambda item: (item["hit_rate_at_5"], item["mrr_at_5"]))
    half_life, l2 = choice["half_life_days"], choice["l2"]
    train, validation, pairs = variants[half_life]
    test = _examples(rows["test"], data, index, half_life, analysis=analysis)
    models = {
        **RULES,
        REFERENCE: None,
        "history_pairwise": _fit(pairs, "base_features", l2),
        "context_pairwise": _fit(pairs, "context_features", l2),
        **{f"without_{name}": _fit(pairs, "context_features", l2, prefixes)
           for name, prefixes in CONTEXT_GROUPS.items()},
    }
    method, baseline = PRIMARY
    comparisons = {
        "context_vs_history": PRIMARY,
        "context_rule_vs_history_rule": ("context_rule", "history_rule"),
        "history_vs_reference": (baseline, REFERENCE),
        "context_vs_reference": (method, REFERENCE),
        **{f"context_vs_without_{name}": (method, f"without_{name}") for name in CONTEXT_GROUPS},
    }
    if trees:
        models.update({
            "history_trees": fit_trees(pairs, "base_features", **TREE_PARAMETERS),
            "context_trees": fit_trees(pairs, "context_features", **TREE_PARAMETERS),
            **{f"trees_without_{name}": fit_trees(pairs, "context_features", excluded=prefixes, **TREE_PARAMETERS)
               for name, prefixes in CONTEXT_GROUPS.items()},
        })
        comparisons.update({
            "trees_context_vs_history": ("context_trees", "history_trees"),
            "trees_vs_linear_history": ("history_trees", baseline),
            "trees_vs_linear_context": ("context_trees", method),
            **{f"trees_context_vs_without_{name}": ("context_trees", f"trees_without_{name}")
               for name in CONTEXT_GROUPS},
        })
    if analysis:
        from .analysis_models import SESSION_SHARE, fit_fm, fit_softmax

        models.update({
            "bayes": {"kind": "bayes"},
            "two_speed_history": {"kind": "two_speed", "session_share": 0.0},
            "two_speed_context": {"kind": "two_speed", "session_share": SESSION_SHARE},
            "history_softmax": fit_softmax(train, context=False),
            "context_softmax": fit_softmax(train, context=True),
            "history_fm": fit_fm(pairs, context=False, seed=seed),
            "context_fm": fit_fm(pairs, context=True, seed=seed),
        })
        comparisons.update({
            "two_speed_context_vs_history": ("two_speed_context", "two_speed_history"),
            "softmax_context_vs_history": ("context_softmax", "history_softmax"),
            "fm_context_vs_history": ("context_fm", "history_fm"),
            "bayes_vs_reference": ("bayes", REFERENCE),
            "two_speed_vs_linear": ("two_speed_context", method),
            "softmax_vs_linear": ("context_softmax", method),
            "fm_vs_linear": ("context_fm", method),
        })
    scored, recommended = score_examples(test, models, limit=max(DEPTHS))
    universe = {item.card.event_id for row in test for item in row.candidates}
    metrics = {}
    for name in models:
        used = len(recommended[name])
        metrics[name] = {**ranking_metrics(scored, name), "recommended_events": used,
                         "catalog_coverage_at_5": used / len(universe) if universe else None}
    for period, group in (("train", train), ("validation", validation), ("test", test)):
        counts[period]["available_target"] = len(group)
        counts[period]["unavailable_target"] = len(rows[period]) - len(group)
    if analysis:
        sensitivity_models = {f"share_{i}": {"kind": "two_speed", "session_share": share}
                              for i, share in enumerate((0.0, 0.25, SESSION_SHARE, 0.9, 1.0))}
        sensitivity_scores, _ = score_examples(test, sensitivity_models)
        analysis_fields = {"session_sensitivity": [
            {"session_share": model["session_share"], **ranking_metrics(sensitivity_scores, key)}
            for key, model in sensitivity_models.items()
        ]}
    else:
        analysis_fields = {}
    return {
        "source": source, "seed": seed,
        "periods": {name: getattr(data, name).isoformat()
                    for name in ("start", "validation_start", "test_start", "end")},
        "protocol": {"k": TOP_K, "window_minutes": window_minutes, "min_weekly_bets": MIN_WEEKLY_BETS,
                     "min_sports": MIN_SPORTS, "bootstrap_samples": bootstrap_samples,
                     "max_sampled_alternatives": MAX_ALTERNATIVES, **TRAINING,
                     **({"trees": TREE_PARAMETERS} if trees else {})},
        "cohort_users": len(cohort),
        "eligible_catalog_events": len(universe),
        "query_counts": counts,
        "training_pairs": len(pairs),
        "validation_grid": grid,
        "parameters": {"half_life_days": half_life, "l2": l2},
        "test_metrics": metrics,
        "reference_distribution": reference_distribution(test),
        "depth_analysis": _depth_analysis(scored, len(rows["test"])),
        "paired_comparisons": {
            name: _bootstrap(scored, left, right, seed, bootstrap_samples)
            for name, (left, right) in comparisons.items()
        },
        "slices": _slices(scored, method, baseline),
        **({"tree_slices": _slices(scored, "context_trees", "history_trees"),
            "tree_examples": {
                "improved": _example(scored, models, comparison=("context_trees", "history_trees")),
                "worsened": _example(scored, models, comparison=("context_trees", "history_trees"), direction=-1),
            }} if trees else {}),
        "example": _example(scored, models),
        "worse_example": _example(scored, models, direction=-1),
        "models": models,
        **analysis_fields,
    }
