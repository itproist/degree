"""Воспроизводимая оценка рекомендаций по журналу сессий."""

import argparse
import json
import os
import platform
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from math import exp
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

from .experiment_data import DATA_VERSION, SCENARIOS, Dataset, LoggedRequest, generate_dataset, load_dataset
from .ranking import (
    DEVICE_SPORT_PREFIX, TIME_SPORT_PREFIX, CardVersion, Opening, RankingRequest, RankingResult,
    load_catalog, rank, score_candidates,
)


WINDOW = timedelta(minutes=5)
TOP_K = 10
MIN_PAIRS = 10
EPOCHS = 30
LEARNING_RATE = 0.4
L2 = 0.01
LABELS = ("observed", "lost_target", "unlinked", "no_open", "incomplete")
ABLATIONS = {
    "without_session_actions": {"session_sport_match", "session_tournament_match"},
    "without_time": {"evening_near_start"},
    "without_device": {"mobile_live"},
    "without_calendar": {"starts_soon", "is_live", "evening_near_start", "mobile_live"},
}
ABLATION_PREFIXES = {
    "without_time": (TIME_SPORT_PREFIX,),
    "without_device": (DEVICE_SPORT_PREFIX,),
}
METHODS = ("popularity", "base", "context", *ABLATIONS)


@dataclass(frozen=True)
class Observation:
    logged: LoggedRequest
    ranking: RankingResult
    label: str
    target: str | None
    alternatives: tuple[str, ...]
    repeat_request: bool
    repeat_visit: bool
    has_prior_open: bool = False


def _links(logs):
    impressions, linked, opens = {}, [], []
    for log in sorted(logs, key=lambda item: (item.at, item.kind, item.event_id)):
        if log.kind == "impression":
            impressions.setdefault(log.event_id, log.at)
        else:
            opens.append(log)
            shown = impressions.get(log.event_id)
            if shown is not None and shown < log.at:
                alternatives = tuple(sorted(
                    event_id for event_id, at in impressions.items()
                    if event_id != log.event_id and at < log.at
                ))
                linked.append((log, alternatives))
    return linked, opens


def _observations(data, periods):
    logs_by_request = defaultdict(set)
    for log in data.interactions:
        if log.source == "feed":
            logs_by_request[log.request_id].add(log)
    sessions = defaultdict(list)
    for logged in data.requests:
        request = logged.ranking
        sessions[request.user_id or None, request.session_id].append(logged)
    next_request = {}
    repeat_requests = set()
    for requests in sessions.values():
        requests.sort(key=lambda item: (item.ranking.at, item.request_id))
        for earlier, later in zip(requests, requests[1:]):
            next_request[earlier.request_id] = later.ranking.at
            repeat_requests.add(later.request_id)

    history = set()
    labeled = []
    prior_visits = {}
    for logged in sorted(data.requests, key=lambda item: (item.ranking.at, item.request_id)):
        request = logged.ranking
        deadline = min(logged.session_end, next_request.get(logged.request_id, logged.session_end))
        logs = [log for log in logs_by_request[logged.request_id]
                if request.at <= log.at < min(logged.session_end, data.end)
                and (log.kind == "impression" or request.at < log.at)]
        linked, opens = _links(logs)
        for log, _ in linked:
            history.add(Opening(log.event_id, log.at, request.user_id, request.session_id))

        period, stop = next((name, stop) for name, _, stop in periods if request.at < stop)
        def in_window(log):
            return log.at <= request.at + WINDOW and log.at < min(deadline, stop)

        target_log, alternatives = next(
            ((log, alternatives) for log, alternatives in linked if in_window(log)),
            (None, ()),
        )
        if target_log:
            label = "observed"
        elif stop <= request.at + WINDOW and stop < deadline:
            label = "incomplete"
        elif any(in_window(log) for log in opens):
            label = "unlinked"
        else:
            label = "no_open"

        user_sessions = prior_visits.setdefault(request.user_id, set()) if request.user_id else set()
        repeat_visit = bool(user_sessions - {request.session_id})
        user_sessions.add(request.session_id)
        labeled.append((logged, period, label, target_log.event_id if target_log else None,
                        alternatives, repeat_visit))

    openings = sorted(history, key=lambda item: (
        item.at, item.event_id, item.user_id or "", item.session_id or "",
    ))
    results = defaultdict(list)
    user_openings = defaultdict(list)
    for opening in openings:
        user_openings[opening.user_id].append(opening)
    for logged, period, label, target, alternatives, repeat_visit in labeled:
        ranking = rank(data.versions, replace(logged.ranking, k=TOP_K), openings)
        candidates = {item.card.event_id for item in ranking.candidates}
        if label == "observed" and target not in candidates:
            label = "lost_target"
        results[period].append(Observation(
            logged, ranking, label, target, tuple(event_id for event_id in alternatives
                                                  if event_id in candidates),
            logged.request_id in repeat_requests, repeat_visit,
            bool(logged.ranking.user_id and any(
                item.at < logged.ranking.at and item.session_id != logged.ranking.session_id
                for item in user_openings[logged.ranking.user_id]
            )),
        ))
    return results


def _training_pairs(observations):
    pairs = []
    for row in observations:
        if row.label != "observed":
            continue
        candidates = {item.card.event_id: item for item in row.ranking.candidates}
        positive = candidates[row.target]
        for event_id in row.alternatives:
            pairs.append((positive, candidates[event_id]))
    return pairs


def _fit(pairs, feature_set, excluded=(), excluded_prefixes=()):
    feature_pairs = [(getattr(positive, feature_set), getattr(negative, feature_set))
                     for positive, negative in pairs]
    features = {name for pair in feature_pairs for candidate in pair for name in candidate}
    names = sorted(name for name in features if name not in excluded
                   and not name.startswith(excluded_prefixes))
    differences = [
        tuple(positive.get(name, 0.0) - negative.get(name, 0.0) for name in names)
        for positive, negative in feature_pairs
    ]
    weights = [0.0] * len(names)
    for _ in range(EPOCHS):
        gradient = [0.0] * len(names)
        for values in differences:
            margin = sum(weight * value for weight, value in zip(weights, values))
            factor = 1.0 / (1.0 + exp(max(-700.0, min(700.0, margin))))
            for index, value in enumerate(values):
                gradient[index] += factor * value
        weights = [weight + LEARNING_RATE * (update / len(pairs) - L2 * weight)
                   for weight, update in zip(weights, gradient)]
    return dict(zip(names, weights))


def _ranked_ids(row, models):
    ranking = row.ranking
    result = {
        "popularity": tuple(item.card.event_id for item in ranking.popularity),
        "base": tuple(item.card.event_id for item in ranking.base),
        "context": tuple(item.card.event_id for item in ranking.context),
    }
    for method, (feature_set, weights) in models.items():
        ordered = score_candidates(ranking.candidates, feature_set, weights, TOP_K)
        result[method] = tuple(item.card.event_id for item in ordered)
    return result


def _metrics(rows, method):
    reciprocals = [scores[method] for _, scores in rows if method in scores]
    return {
        "targets": len(reciprocals),
        "mrr_at_10": mean(reciprocals) if reciprocals else None,
        "hit_rate_at_10": mean(score > 0 for score in reciprocals) if reciprocals else None,
    }


def _comparison(scored, seed, bootstrap_samples, *, method="context", baseline="base",
                empty_unit="sessions"):
    clusters = defaultdict(list)
    for row, scores in scored:
        if method in scores and baseline in scores:
            request = row.logged.ranking
            key = ("users", request.user_id) if request.user_id else ("sessions", request.session_id)
            clusters[key].append(scores[method] - scores[baseline])
    groups = [(sum(values), len(values)) for values in clusters.values()]
    if not groups:
        return {empty_unit: 0, "mrr_difference": None, "confidence_interval_95": None}
    rng = random.Random(seed)
    differences = []
    for _ in range(bootstrap_samples):
        sample = rng.choices(groups, k=len(groups))
        differences.append(sum(value for value, _ in sample) / sum(count for _, count in sample))
    bounds = [_percentile(differences, 0.025), _percentile(differences, 0.975)]
    return {
        **Counter(unit for unit, _ in clusters),
        "mrr_difference": sum(value for value, _ in groups) / sum(count for _, count in groups),
        "confidence_interval_95": bounds,
    }


def _scores(target, order):
    return {method: 1.0 / (event_ids.index(target) + 1) if target in event_ids else 0.0
            for method, event_ids in order.items()}


def _tournament(card):
    return card.sport, card.tournament


def _tournament_fields(key):
    sport, tournament = key
    return {"sport": sport, "tournament": tournament}


def _summarize(rows, models):
    methods = tuple(method for method in METHODS if method in models or method in METHODS[:3])
    scored, coverage = [], defaultdict(Counter)
    slices = {key: defaultdict(list) for key in ("request", "visit", "device", "status")}
    tournament_slices = defaultdict(list)
    position_examples = {"improved": [], "worsened": []}
    for row in rows:
        request, ranking = row.logged.ranking, row.ranking
        candidates = {item.card.event_id: item.card for item in ranking.candidates}
        excluded = {item.card.event_id: item for item in ranking.excluded}
        target_card = candidates.get(row.target)

        for item in excluded.values():
            counts = coverage[_tournament(item.card)]
            counts["loaded"] += 1
            counts[f"excluded_{item.reason}"] += 1
        for card in candidates.values():
            counts = coverage[_tournament(card)]
            counts["loaded"] += 1
            counts["eligible"] += 1
        order = _ranked_ids(row, models)
        for method, event_ids in order.items():
            for event_id in event_ids:
                coverage[_tournament(candidates[event_id])][f"top_10_{method}"] += 1

        scores = _scores(row.target, order) if row.label == "observed" else {}
        entry = (row, scores)
        scored.append(entry)
        slices["request"]["repeat" if row.repeat_request else "first"].append(entry)
        slices["visit"]["repeat" if row.repeat_visit else "first"].append(entry)
        slices["device"][request.device or "unknown"].append(entry)
        if target_card:
            key = _tournament(target_card)
            coverage[key]["targets"] += 1
            slices["status"][target_card.status].append(entry)
            tournament_slices[key].append(entry)
            direction = "improved" if scores["context"] > scores["base"] else "worsened"
            examples = position_examples[direction]
            if scores["context"] != scores["base"] and len(examples) < 5:
                examples.append({
                    "request_id": row.logged.request_id,
                    "event_id": row.target,
                    **_tournament_fields(key),
                    "base_position": order["base"].index(row.target) + 1
                    if row.target in order["base"] else None,
                    "context_position": order["context"].index(row.target) + 1
                    if row.target in order["context"] else None,
                })
        elif row.label == "lost_target":
            known = excluded.get(row.target)
            key = _tournament(known.card) if known else (None, None)
            coverage[key]["lost_targets"] += 1

    labels = Counter(row.label for row in rows)
    tournament_set = {key for key, counts in coverage.items() if counts["loaded"]}
    eligible_tournaments = {key for key, counts in coverage.items() if counts["eligible"]}
    top_coverage = {
        method: sum(coverage[key][f"top_10_{method}"] > 0 for key in eligible_tournaments)
        / len(eligible_tournaments) if eligible_tournaments else None for method in methods
    }
    tournament_metrics = {
        method: [_metrics(entries, method)["mrr_at_10"] for entries in tournament_slices.values()]
        for method in methods
    }
    return {
        "requests": len(rows),
        "labels": {label: labels[label] for label in LABELS},
        "no_open_rate": labels["no_open"] / len(rows) if rows else None,
        "lost_target_rate": labels["lost_target"] / (labels["observed"] + labels["lost_target"])
        if labels["observed"] + labels["lost_target"] else None,
        "metrics": {method: _metrics(scored, method) for method in methods},
        "slices": {
            **{
                group: {key: {method: _metrics(entries, method) for method in methods}
                        for key, entries in sorted(entries_by_key.items())}
                for group, entries_by_key in slices.items()
            },
            "tournament": [
                {**_tournament_fields(key),
                 "metrics": {method: _metrics(tournament_slices[key], method) for method in methods}}
                for key in sorted(tournament_set)
            ],
        },
        "coverage": {
            "tournaments": [
                {**_tournament_fields(key), "loaded": counts["loaded"], "eligible": counts["eligible"],
                 "targets": counts["targets"], "lost_targets": counts["lost_targets"],
                 "top_10": {method: counts[f"top_10_{method}"] for method in methods},
                 "excluded": {reason: value for reason, value in counts.items()
                              if reason.startswith("excluded_")}}
                for key, counts in sorted(coverage.items(), key=lambda row: (row[0][0] is None, row[0]))
            ],
            "loaded_tournaments": len(tournament_set),
            "eligible_tournaments": len(eligible_tournaments),
            "eligible_tournament_rate": len(eligible_tournaments) / len(tournament_set)
            if tournament_set else None,
            "tournament_rate_at_10": top_coverage,
            "tournaments_without_targets": sum(not coverage[key]["targets"] for key in tournament_set),
            "macro_tournament_mrr_at_10": {
                method: mean(values) if values else None
                for method, values in tournament_metrics.items()
            },
        },
        "position_examples": position_examples,
    }, scored


def _full_weeks(start, end):
    midnight = start.replace(hour=0, minute=0, second=0, microsecond=0)
    monday = midnight - timedelta(days=midnight.weekday())
    week = timedelta(days=7)
    if monday < start:
        monday += week
    return max(0, (end - monday) // week)


def _line_comparison(rows, models, line, seed, bootstrap_samples):
    eligible = [row for row in rows if row.has_prior_open]
    scored = []
    for row in eligible:
        if row.label != "observed":
            continue
        positions = line[row.logged.request_id]
        candidates = [candidate for candidate in row.ranking.candidates
                      if candidate.card.event_id in positions]
        if len(candidates) != len(positions) or row.target not in positions:
            raise ValueError(f"Порядок линии расходится с каталогом запроса {row.logged.request_id}")
        order = {"line": tuple(sorted(positions, key=positions.__getitem__)[:TOP_K])}
        for method in ("base", "context"):
            features, weights = models[method]
            order[method] = tuple(item.card.event_id for item in
                                  score_candidates(candidates, features, weights, TOP_K))
        scored.append((row, _scores(row.target, order)))
    return {
        "requests": len(eligible),
        "excluded_without_prior_open": len(rows) - len(eligible),
        "metrics": {method: _metrics(scored, method) for method in ("line", "base", "context")},
        "context_minus_line": _comparison(scored, seed, bootstrap_samples,
                                          baseline="line", empty_unit="users"),
        "base_minus_line": _comparison(scored, seed, bootstrap_samples,
                                       method="base", baseline="line", empty_unit="users"),
        "context_minus_base": _comparison(scored, seed, bootstrap_samples, empty_unit="users"),
    }


def run_experiment(data: Dataset, *, seed: int = 42, bootstrap_samples: int = 1000,
                   line=None, boundaries=None) -> dict:
    """Обучить на первом периоде и вернуть детерминированный отчёт по трём периодам."""
    if bootstrap_samples < 2:
        raise ValueError("Для бутстрэпа нужно не менее двух повторов")
    duration = data.end - data.start
    train_end = data.start + duration * 0.70
    validation_end = data.start + duration * 0.85
    if boundaries:
        train_end, validation_end = boundaries
    periods = (("train", data.start, train_end), ("validation", train_end, validation_end),
               ("test", validation_end, data.end))
    observations = _observations(data, periods)
    pairs = _training_pairs(observations["train"])
    if line is not None and len(pairs) < MIN_PAIRS:
        raise ValueError(f"Для сравнения обученной подборки нужно не менее {MIN_PAIRS} пар")
    models = {}
    if len(pairs) >= MIN_PAIRS:
        models["base"] = ("base_features", _fit(pairs, "base_features"))
        models["context"] = ("context_features", _fit(pairs, "context_features"))
        for method, features in ABLATIONS.items():
            models[method] = (
                "context_features", _fit(pairs, "context_features", features,
                                         ABLATION_PREFIXES.get(method, ())),
            )
    reports = {}
    for name, start, end in periods:
        summary, scored = _summarize(observations[name], models)
        reports[name] = {
            "start": start.isoformat(),
            "end_exclusive": end.isoformat(),
            "full_utc_weeks": _full_weeks(start, end),
            **summary,
        }
        if name == "test":
            reports[name]["context_minus_base"] = _comparison(scored, seed, bootstrap_samples)
            if line is not None:
                reports[name]["line_comparison"] = _line_comparison(
                    observations[name], models, line, seed, bootstrap_samples,
                )
    return {
        "k": TOP_K,
        "window_seconds": WINDOW.total_seconds(),
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": seed,
        "training": {
            "pairs": len(pairs),
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "l2": L2,
            "fallback_reason": None if models else f"Для обучения нужно не менее {MIN_PAIRS} пар",
            "weights": {method: weights for method, (_, weights) in models.items()},
        },
        "periods": reports,
    }


def _percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def benchmark(training, *, repeats=50, sizes=(24, 240, 2400)):
    """Измерить снимок, признаки и три выдачи для трёх размеров календаря."""
    if repeats < 1:
        raise ValueError("Для замера нужен хотя бы один повтор")
    at = datetime(2026, 9, 7, 16, tzinfo=timezone.utc)
    request = RankingRequest(at, device="mobile")
    measurements = []
    for size in sizes:
        versions = tuple(
            CardVersion(str(index), "Футбол", f"Лига {index % 12}", f"Матч {index}",
                        ("Команда 1", "Команда 2"), at + timedelta(minutes=index % 360),
                        at - timedelta(hours=12))
            for index in range(size)
        )
        weights = training["weights"]
        parameters = {"base_weights": weights.get("base"),
                      "context_weights": weights.get("context")}
        rank(versions, request, **parameters)
        samples = []
        for _ in range(repeats):
            start = perf_counter_ns()
            rank(versions, request, **parameters)
            samples.append((perf_counter_ns() - start) / 1e6)
        measurements.append({
            "cards": size,
            "median_ms": median(samples),
            "p95_ms": _percentile(samples, 0.95),
        })
    return {
        "repeats": repeats,
        "platform": platform.platform(),
        "processor": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or None,
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "measurements": measurements,
    }


def _write_json(path, value):
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, sort_keys=True,
                  default=datetime.isoformat)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description="Сравнить рекомендации на журнале сессий")
    parser.add_argument("--seed", type=int, default=42, help="Зерно генератора и бутстрэпа")
    parser.add_argument("--scenario", choices=SCENARIOS, default="context",
                        help="Сценарий синтетического журнала")
    parser.add_argument("--days", type=int, default=70, help="Длительность синтетического журнала")
    parser.add_argument("--input", type=Path, help="Прочитать журнал и календарь из JSON или XLSX")
    parser.add_argument("--catalog", type=Path, help="Заменить календарь версиями карточек из JSON")
    parser.add_argument("--output", type=Path, help="Записать метрики и срезы в JSON")
    parser.add_argument("--log", type=Path, help="Сохранить версии карточек и журнал в JSON")
    parser.add_argument("--benchmark", type=Path, help="Записать отдельный JSON с замерами времени")
    parser.add_argument("--repeats", type=int, default=50, help="Число повторов замера для размера")
    parser.add_argument("--bootstrap-samples", type=int, default=1000, help="Повторы бутстрэпа")
    args = parser.parse_args()
    try:
        if args.benchmark and args.repeats < 1:
            raise ValueError("Для замера нужен хотя бы один повтор")
        destinations = [path.resolve() for path in (args.output, args.log, args.benchmark) if path]
        if len(set(destinations)) != len(destinations):
            raise ValueError("У отчёта, журнала и замеров должны быть разные пути")
        for source in (args.input, args.catalog):
            if source and any(
                source.resolve() == destination
                or (source.exists() and destination.exists() and source.samefile(destination))
                for destination in destinations
            ):
                raise ValueError(f"Выходной файл не должен перезаписывать входной файл {source}")
        workbook = args.input is not None and args.input.suffix.lower() == ".xlsx"
        line = boundaries = None
        if workbook:
            from .workbook import load_workbook_journal

            data, line, boundaries = load_workbook_journal(args.input)
        else:
            data = (load_dataset(args.input) if args.input else
                    generate_dataset(seed=args.seed, scenario=args.scenario, days=args.days))
        if args.catalog:
            data = replace(data, versions=load_catalog(args.catalog))
        report = run_experiment(data, seed=args.seed, bootstrap_samples=args.bootstrap_samples,
                                line=line, boundaries=boundaries)
        report["data"] = {
            "version": "xlsx-line-v1" if workbook else "json-journal-v1" if args.input else DATA_VERSION,
            "workbook": str(args.input) if workbook else None,
            "scenario": args.scenario if not args.input else None,
            "generator_seed": args.seed if not args.input else None,
            "catalog": str(args.catalog) if args.catalog else None,
        }
        if args.output:
            _write_json(args.output, report)
        else:
            print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))
        if args.log:
            _write_json(args.log, asdict(data))
        if args.benchmark:
            _write_json(args.benchmark, benchmark(report["training"], repeats=args.repeats))
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
