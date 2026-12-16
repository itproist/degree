"""Оценка адаптивного веса контекста и задержки получения линии."""

import argparse
import json
from dataclasses import replace
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from statistics import mean

from .analysis_models import SESSION_SHARE, score_parts
from .bet_data import CONTEXT_STRENGTH, load_bet_dataset, synthetic_bet_dataset
from .bet_evaluation import (
    _bootstrap, _cohort, _examples, _label, _value, ranking_metrics, reference_distribution, score_examples,
)
from .bet_ranking import REFERENCE, RULES, BetIndex, build_features, recommend


DELAYS = (0, 1, 5, 10)
WITHDRAWAL_AGES = (0.5, 2, 4, 7, 9)
SCALES = (4.0, 2.0, 1.0, 0.25)
HALF_LIFE = 30
HISTORY = {"kind": "two_speed", "session_share": 0.0}
FIXED = {"kind": "two_speed", "session_share": SESSION_SHARE}


def _adaptive(scale):
    return {**FIXED, "evidence_scale": scale}


def _weights(scored, models):
    return {name: ranking_metrics(scored, name) for name in models}


def compare_context(validation, test, *, seed, bootstrap):
    if not validation or not test:
        raise ValueError("Для сравнения нужны доступные цели на настройке и тесте")
    grid_models = {scale: _adaptive(scale) for scale in SCALES}
    grid_scored, _ = score_examples(validation, grid_models)
    grid = _weights(grid_scored, grid_models)
    scale = max(SCALES, key=lambda value: (grid[value]["hit_rate_at_5"], grid[value]["mrr_at_5"]))
    models = {"history": HISTORY, "fixed": FIXED, "adaptive": grid_models[scale]}
    scored, _ = score_examples(test, models)
    return {
        "validation_grid": [{"scale": value, **grid[value]} for value in SCALES],
        "scale": scale,
        "metrics": _weights(scored, models),
        "adaptive_vs_fixed": _bootstrap(scored, "adaptive", "fixed", seed, bootstrap),
        "adaptive_vs_history": _bootstrap(scored, "adaptive", "history", seed, bootstrap),
        "by_signal": {
            signal: _weights([(row, ranks) for row, ranks in scored
                              if bool(row.candidates[0].session_evidence) == present], models)
            for signal, present in (("absent", False), ("present", True))
        },
    }


def _positions(order, query, source_ids):
    position = next((item.position for item in order if item.card.event_id == query.target), None)
    hit, rr = _value(position)
    valid_hit, valid_rr = _value(position if query.target in source_ids else None)
    return {
        "slots": len(order), "stale_slots": sum(item.card.event_id not in source_ids for item in order),
        "target_rank": position, "raw_hit": hit, "raw_rr": rr, "valid_hit": valid_hit, "valid_rr": valid_rr,
    }


def delay_experiment(rows, data, index, *, seed):
    """Парный стресс-тест на независимых снимках одного и того же набора запросов."""
    scenarios = {delay: [] for delay in DELAYS}
    for query in rows:
        at = query.request.at
        candidates = build_features(data.versions, query.request, index, HALF_LIFE, analysis=True)
        if not candidates or query.target not in {item.card.event_id for item in candidates}:
            continue
        order = recommend(candidates, {"fixed": FIXED})["fixed"]
        # A traceable, deterministic choice independent of the actual bet.
        draw = sha256(f"{seed}:{query.request_id}".encode()).digest()
        age = WITHDRAWAL_AGES[draw[0] % len(WITHDRAWAL_AGES)]
        withdrawn = order[draw[1] % len(order)].card
        effective = at - timedelta(minutes=age)
        # An injected change must follow the latest version of the chosen card.
        if effective <= withdrawn.received_at:
            continue
        source_ids = {item.card.event_id for item in candidates} - {withdrawn.event_id}
        for delay, detail in scenarios.items():
            received = effective + timedelta(minutes=delay)
            update = replace(withdrawn, available=False, received_at=received)
            view = build_features((*data.versions, update), query.request, index, HALF_LIFE, analysis=True)
            observed = recommend(view, {"fixed": FIXED})["fixed"]
            detail.append({
                "request_id": query.request_id, "profile": query.request.user_id,
                "query_at": at.isoformat(), "withdrawn_id": withdrawn.event_id,
                "source_change_at": effective.isoformat(), "received_at": received.isoformat(),
                "target_at_source": query.target in source_ids,
                "target_in_snapshot": any(item.card.event_id == query.target for item in view),
                **_positions(observed, query, source_ids),
            })
    if not scenarios[0]:
        raise ValueError("Нет запросов с подходящими версиями для стресс-теста")
    summary = []
    for delay, detail in scenarios.items():
        slots = sum(row["slots"] for row in detail)
        summary.append({
            "delay": delay, "queries": len(detail), "slots": slots,
            "stale_slots": sum(row["stale_slots"] for row in detail),
            "stale_rate": sum(row["stale_slots"] for row in detail) / slots if slots else None,
            "source_targets_lost": sum(not row["target_at_source"] for row in detail),
            "snapshot_targets_lost": sum(not row["target_in_snapshot"] for row in detail),
            "raw_hit_rate": mean(row["raw_hit"] for row in detail),
            "valid_hit_rate": mean(row["valid_hit"] for row in detail),
            "valid_mrr": mean(row["valid_rr"] for row in detail),
        })
    zero = summary[0]["valid_hit_rate"]
    for row in summary:
        row["valid_hit_change"] = row["valid_hit_rate"] - zero
    return {"summary": summary, "detail": scenarios, "otherwise_available_queries": len(rows),
            "withdrawal_ages_minutes": WITHDRAWAL_AGES, "seed": seed}


def _label_periods(data, index):
    rows, _ = _label(data, index, _cohort(data, index), timedelta(minutes=30))
    return rows


def _context_for_period(data, index, rows, seed, bootstrap):
    groups = [_examples(rows[name], data, index, HALF_LIFE, analysis=True)
              for name in ("validation", "test")]
    return compare_context(*groups, seed=seed, bootstrap=bootstrap), groups[1]


def _worked_example(rows, scale):
    models = {"history": HISTORY, "fixed": FIXED, "adaptive": _adaptive(scale)}
    scored, _ = score_examples(rows, models)
    row, _ = max(scored, key=lambda pair: abs(
        _value(pair[1]["fixed"])[1] - _value(pair[1]["adaptive"])[1]))
    orders = recommend(row.candidates, models, limit=len(row.candidates))
    by_id = {candidate.card.event_id: candidate for candidate in row.candidates}
    fixed_top = [item.card.event_id for item in orders["fixed"]]
    adaptive_top = [item.card.event_id for item in orders["adaptive"]]
    ids = list(dict.fromkeys([row.query.target, *fixed_top[:5], *adaptive_top[:5]]))
    return {
        "request": row.query.request_id, "target": row.query.target,
        "evidence": row.candidates[0].session_evidence,
        "cards": [{
            "event": event, "title": by_id[event].card.title,
            "history_rank": next(item.position for item in orders["history"] if item.card.event_id == event),
            "fixed_rank": fixed_top.index(event) + 1, "adaptive_rank": adaptive_top.index(event) + 1,
            "long": by_id[event].interest[1], "short": by_id[event].interest[2],
            "calendar": score_parts(by_id[event], HISTORY)["calendar"],
        } for event in ids],
    }


def run_final(data, *, seeds, weeks, bootstrap):
    index = BetIndex(data.bets)
    rows = _label_periods(data, index)
    context, test = _context_for_period(data, index, rows, seeds[0], bootstrap)
    baseline = reference_distribution(test)
    baselines = {REFERENCE: None, "context_rule": RULES["context_rule"],
                 "start": ("base_features", {"near_start": 1.0})}
    baseline_scored, _ = score_examples(test, baselines)
    context["example"] = _worked_example(test, context["scale"])
    windows = []
    week = timedelta(days=7)
    for seed in seeds:
        for scenario in CONTEXT_STRENGTH:
            synthetic = synthetic_bet_dataset(seed, scenario, test_weeks=weeks)
            synthetic_index = BetIndex(synthetic.bets)
            for number in range(weeks):
                start = synthetic.test_start + number * week
                end = start + week
                fold = replace(synthetic, validation_start=start - week, test_start=start, end=end,
                               requests=tuple(query for query in synthetic.requests if query.ranking.at < end))
                result, _ = _context_for_period(fold, synthetic_index, _label_periods(fold, synthetic_index),
                                                seed, bootstrap)
                windows.append({"seed": seed, "scenario": scenario, "week": number + 1,
                                "start": start.isoformat(), "end": end.isoformat(), **result})
    weekly = []
    for scenario in CONTEXT_STRENGTH:
        group = [row for row in windows if row["scenario"] == scenario]
        differences = [row["adaptive_vs_fixed"]["hit_rate_difference"] for row in group]
        weekly.append({
            "scenario": scenario, "windows": len(group),
            "hit": {name: mean(row["metrics"][name]["hit_rate_at_5"] for row in group)
                    for name in ("history", "fixed", "adaptive")},
            "mrr": {name: mean(row["metrics"][name]["mrr_at_5"] for row in group)
                    for name in ("history", "fixed", "adaptive")},
            "adaptive_vs_fixed": mean(differences), "delta_min": min(differences),
            "delta_max": max(differences), "positive": sum(value > 0 for value in differences),
            "negative": sum(value < 0 for value in differences),
        })
    return {"context": context, "weekly": weekly, "windows": windows, "reference": baseline,
            "baseline_metrics": _weights(baseline_scored, baselines),
            "delays": delay_experiment([row.query for row in test], data, index, seed=seeds[0]),
            "half_life_days": HALF_LIFE, "bootstrap": bootstrap, "seeds": seeds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    before = sha256(args.input.read_bytes()).hexdigest()
    data = load_bet_dataset(args.input)
    result = run_final(data, seeds=(7, 42, 137), weeks=3, bootstrap=1000)
    if before != sha256(args.input.read_bytes()).hexdigest():
        raise ValueError("Входной журнал изменился во время расчёта")
    result.update(input_sha256=before, simulated_bets=data.simulated_bets)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(f"Отчёт сохранён в {args.output}")


if __name__ == "__main__":
    main()
