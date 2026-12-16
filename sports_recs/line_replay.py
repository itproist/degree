"""Контроль смены линии при фиксированной наблюдаемой истории запроса."""

from bisect import bisect_left
from dataclasses import replace
from datetime import timedelta

from .analysis_models import ALPHA, SESSION_SHARE, score_parts, sport_counts
from .bet_evaluation import _label
from .bet_ranking import REFERENCE, TOP_K, BetIndex, build_features, recommend
from .bet_report import MODEL_NAMES
from .ranking import SessionAction, _snapshot


def _later(at, minutes):
    return at + timedelta(minutes=minutes)


def _version(card):
    return {
        "event_id": card.event_id, "sport": card.sport, "tournament": card.tournament, "title": card.title,
        "starts_at": card.starts_at.isoformat(), "received_at": card.received_at.isoformat(),
        "status": card.status, "available": card.available,
    }


def _availability(card, at, blocked):
    if card is None:
        return "Версия ещё не получена"
    if card.status in {"cancelled", "postponed", "finished"}:
        return {"cancelled": "Матч отменён", "postponed": "Новая дата ещё не назначена",
                "finished": "Матч завершён"}[card.status]
    if not card.available:
        return "Снят с линии"
    if card.kind != "event" or card.status != "scheduled":
        return "Вне предматчевой линии"
    if card.starts_at <= at:
        return "Матч уже начался"
    if card.event_id in blocked:
        return "Смоделированное ограничение для клиента"
    return "Доступен"


def _model_changes(orders, previous, event_id, current_ids):
    results = {}
    for name, order in orders.items():
        top = order[:TOP_K]
        top_ids = {item.card.event_id for item in top}
        earlier = {item.card.event_id for item in previous.get(name, ())}
        union = top_ids | earlier
        results[name] = {
            "target_rank": next((item.position for item in order if item.card.event_id == event_id), None),
            "jaccard_at_5": len(top_ids & earlier) / len(union) if previous and union else None,
            "removed_invalid": sorted(earlier - current_ids),
            "invalid_in_current_top": len(top_ids - current_ids),
            "new_in_top": sorted(top_ids - earlier) if previous else [],
            "top": [{"event_id": item.card.event_id, "title": item.card.title,
                     "position": item.position, "score": item.score} for item in top],
        }
    return results


def replay_line(data, report, request_id, *, versions=None):
    query = next((query for query in data.requests if query.request_id == request_id), None)
    if query is None:
        raise ValueError(f"Запрос {request_id} отсутствует в журнале")
    at = query.ranking.at
    request = replace(query.ranking, actions=tuple(
        action for action in query.ranking.actions if action.at < at and action.sport
    ))
    horizon = timedelta(minutes=report["protocol"]["window_minutes"])
    index = BetIndex(data.bets)
    period_labels, _ = _label(data, index, {item.ranking.user_id for item in data.requests}, horizon)
    target = next((row.target_bet for group in period_labels.values() for row in group
                   if row.request_id == request_id), None)
    if target is None:
        raise ValueError("У запроса нет наблюдаемой ставки в пределах окна привязки")
    stop = bisect_left(index.bets, at, key=lambda bet: bet.at)
    frozen = BetIndex(index.bets[:stop])
    models, half_life = report["models"], report["parameters"]["half_life_days"]
    initial = build_features(data.versions, request, frozen, half_life, analysis=True)
    by_id = {item.card.event_id: item.card for item in initial}
    if target.event_id not in by_id or len(initial) < 3:
        raise ValueError("Для сценария нужны доступный целевой матч и минимум две альтернативы")
    reference = recommend(initial, {REFERENCE: None}, line_order=query.line_order, limit=len(initial))[REFERENCE]
    target_card = by_id[target.event_id]
    withdrawn, restricted = [item.card for item in reference if item.card.event_id != target.event_id][:2]
    delayed = replace(target_card, starts_at=target_card.starts_at + timedelta(hours=4),
                      received_at=_later(at, 5))
    removed = replace(withdrawn, available=False, received_at=_later(at, 10))
    cancelled = replace(delayed, status="cancelled", available=False, received_at=_later(at, 15))
    restored = replace(removed, available=True, received_at=_later(at, 20))
    simulated = (delayed, removed, cancelled, restored)
    if versions is None:
        versions = (*data.versions, *simulated)
    elif any(card not in versions for card in simulated):
        raise ValueError("В копии Excel отсутствует одна из контрольных версий линии")

    events = (target_card.event_id, withdrawn.event_id, restricted.event_id)
    scenarios = (
        ("Исходная выдача", 0, None, None, False),
        ("До получения переноса", 4, delayed.received_at, delayed.event_id, False),
        ("Получен перенос", 6, delayed.received_at, delayed.event_id, False),
        ("Матч снят с линии", 11, removed.received_at, removed.event_id, False),
        ("Ограничение для клиента", 13, _later(at, 12), restricted.event_id, True),
        ("Целевой матч отменён", 16, cancelled.received_at, cancelled.event_id, True),
        ("Матч вернулся в линию", 21, restored.received_at, restored.event_id, True),
    )
    previous, steps = {}, []
    for label, minutes, update, changed, restricted_now in scenarios:
        timestamp = _later(at, minutes)
        replay = replace(request, at=timestamp)
        blocked = {restricted.event_id} if restricted_now else set()
        snapshot = {card.event_id: card for card in _snapshot(versions, timestamp)}
        visible = snapshot.keys() - blocked
        candidates = build_features(versions, replay, frozen, half_life, analysis=True, visible_events=visible)
        orders = recommend(candidates, models, limit=len(candidates),
                           line_order=query.line_order if minutes == 0 else ())
        candidate_ids = {item.card.event_id for item in candidates}
        independently_available = {card.event_id for card in snapshot.values()
                                   if _availability(card, timestamp, blocked) == "Доступен"}
        steps.append({
            "case": label, "at": timestamp.isoformat(),
            "update_at": update.isoformat() if update else None,
            "observed_update_delay_s": int((timestamp - update).total_seconds()) if update and timestamp >= update else None,
            "updated_event_id": changed,
            "candidates": len(candidates),
            "candidates_for_control_client": len(candidates) + sum(
                _availability(snapshot.get(event), timestamp, set()) == "Доступен" for event in blocked
            ),
            "tracked": [{
                "event_id": event_id, "title": by_id[event_id].title,
                "version_at": snapshot[event_id].received_at.isoformat() if event_id in snapshot else None,
                "starts_at": snapshot[event_id].starts_at.isoformat() if event_id in snapshot else None,
                "available_for_client": event_id in candidate_ids,
                "for_client": _availability(snapshot.get(event_id), timestamp, blocked),
                "for_control_client": _availability(snapshot.get(event_id), timestamp, set()),
            } for event_id in events],
            "eligibility_matches_snapshot": candidate_ids == independently_available,
            "models": _model_changes(orders, previous, target.event_id, independently_available),
        })
        previous = {name: order[:TOP_K] for name, order in orders.items()}

    observed = request.actions
    prior = max(observed, key=lambda action: action.at, default=None)
    alternative = (target_card if prior is None or target_card.sport != prior.sport else
                   next((item.card for item in reference if item.card.sport != prior.sport), None))
    modes = {"recorded": observed, "no_context": ()}
    if alternative:
        action_at = prior.at if prior else at - timedelta(minutes=1)
        switched = SessionAction(action_at, alternative.sport, alternative.tournament)
        modes["other_sport"] = tuple(action for action in observed if action is not prior) + (switched,)
    comparisons = {}
    rank_sensitivity = {}
    shares = (0.0, 0.25, SESSION_SHARE, 0.9, 1.0)
    for mode, actions in modes.items():
        changed_request = (replace(request, actions=actions, device=None, local_utc_offset_minutes=None)
                           if mode == "no_context" else replace(request, actions=actions))
        candidates = build_features(data.versions, changed_request, frozen, half_life, analysis=True)
        rankings = recommend(candidates, models, limit=len(candidates), line_order=query.line_order)
        comparisons[mode] = {
            "actions": [{"sport": action.sport, "tournament": action.tournament} for action in actions],
            "models": _model_changes(rankings, {}, target.event_id, {item.card.event_id for item in candidates}),
        }
        cases = {str(share): {"kind": "two_speed", "session_share": share} for share in shares}
        by_share = recommend(candidates, cases, limit=len(candidates))
        rank_sensitivity[mode] = [
            next((item.position for item in by_share[str(share)] if item.card.event_id == target.event_id), None)
            for share in shares
        ]
    known = {card.event_id: card for card in _snapshot(data.versions, at)}
    history = frozen.before(request.user_id, at)
    global_counts, user_counts = sport_counts(known, frozen.bets, history, at)
    sport_values = {item.card.sport: item.interest for item in initial}
    for sport in {card.sport for card in known.values()} - sport_values.keys():
        sport_values[sport] = None
    formula_sample = {
        "alpha": ALPHA, "session_share": SESSION_SHARE,
        "all_bets": sum(global_counts.values()), "user_bets": sum(user_counts.values()),
        "sports": [{"sport": sport, "all_bets": global_counts[sport], "user_bets": user_counts[sport],
                    "long": values[1] if values else None, "short": values[2] if values else None}
                   for sport, values in sorted(sport_values.items())],
        "candidates": [{
            "event_id": candidate.card.event_id, "title": candidate.card.title, "sport": candidate.card.sport,
            "starts_at": candidate.card.starts_at.isoformat(),
            "near_start": candidate.base_features["near_start"],
            "softmax_logit": score_parts(candidate, models["context_softmax"])["linear"],
            "fm": score_parts(candidate, models["context_fm"]),
        } for candidate in sorted(initial, key=lambda item: (item.card.starts_at, item.card.event_id))]
        if "context_softmax" in models and "context_fm" in models else [],
    }
    cold_start = []
    for size in (0, 3, 30):
        limited = history[-size:] if size else ()
        cards = build_features(data.versions, request, frozen, half_life, analysis=True,
                               history_override=limited)
        order = recommend(cards, {"bayes": {"kind": "bayes"}}, limit=len(cards))["bayes"]
        _, personal = sport_counts(known, frozen.bets, limited, at)
        cold_start.append({
            "size": len(limited),
            "target_rank": next(item.position for item in order if item.card.event_id == target.event_id),
            "top_sport": order[0].card.sport,
            "sports": {sport: {"user_bets": personal[sport], "score": item.interest[0]}
                       for sport, item in {card.card.sport: card for card in cards}.items()},
        })
    return {
        "request_id": request_id, "user_id": request.user_id, "initial_at": at.isoformat(),
        "target_event_id": target.event_id, "target_title": target_card.title, "target_bet_at": target.at.isoformat(),
        "source": "смоделированные обновления линии поверх истории Excel",
        "new_versions": [_version(card) for card in simulated],
        "restricted_event_id": restricted.event_id,
        "steps": steps, "context_comparison": comparisons, "formula_sample": formula_sample,
        "cold_start": cold_start,
        "target_rank_sensitivity": [{"session_share": share, **{mode: ranks[i]
                                                               for mode, ranks in rank_sensitivity.items()}}
                                    for i, share in enumerate(shares)],
    }


def render_replay(report):
    models = ("line_or_popularity", "context_pairwise", "context_trees", "bayes",
              "two_speed_context", "context_softmax", "context_fm")
    models = [name for name in models if name in report["steps"][0]["models"]]
    lines = [
        "# Анализ актуальности линии", "",
        f"Запрос {report['request_id']}, профиль {report['user_id']}. "
        f"Целевой матч — {report['target_title']}.",
        "Обновления линии и ограничение клиента смоделированы. История ставок и известные действия "
        "зафиксированы на момент исходного запроса. Время в таблице указано в UTC.", "",
        "## Обновления и доступность",
        "",
        "| Контрольная точка | Время | Кандидаты клиента | Контрольный клиент | "
        "Позиция цели в линейной модели | Задержка контрольной сверки, с |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for step in report["steps"]:
        rank = step["models"]["context_pairwise"]["target_rank"]
        delay = step["observed_update_delay_s"]
        lines.append(f"| {step['case']} | {step['at'][11:19]} | {step['candidates']} | "
                     f"{step['candidates_for_control_client']} | {rank or '—'} | "
                     f"{delay if delay is not None else '—'} |")
    lines.extend(["", "## Контроль состава топ‑5", "",
                  "| Модель | Исключённых из прежних топ‑5 за все переходы "
                  "| Недопустимых в обновлённых топ‑5 | Минимальный Жаккар@5 между соседними точками |",
                  "| --- | ---: | ---: | ---: |"])
    for name in models:
        steps = [step["models"][name] for step in report["steps"]]
        removed = sum(len(data["removed_invalid"]) for data in steps)
        invalid = sum(data["invalid_in_current_top"] for data in steps)
        similarity = min(data["jaccard_at_5"] for data in steps if data["jaccard_at_5"] is not None)
        lines.append(f"| {MODEL_NAMES[name]} | {removed} | {invalid} | {similarity:.3f} |")
    lines.extend(["", "## Смена контекста при одной линии", "",
                  "| Модель | Записанные действия | Без контекста | Смена вида спорта |",
                  "| --- | ---: | ---: | ---: |"])
    comparisons = report["context_comparison"]
    for name in models:
        ranks = [comparisons.get(mode, {}).get("models", {}).get(name, {}).get("target_rank")
                 for mode in ("recorded", "no_context", "other_sport")]
        lines.append(f"| {MODEL_NAMES[name]} | {' | '.join(str(rank or '—') for rank in ranks)} |")
    lines.extend(["", "## Позиция цели при разных весах сессии", "",
                  "| Вес сессии | Записанные действия | Изменённый вид спорта |",
                  "| ---: | ---: | ---: |"])
    for row in report["target_rank_sensitivity"]:
        lines.append(f"| {row['session_share']:.2f} | {row['recorded'] or '—'} | "
                     f"{row.get('other_sport') or '—'} |")
    lines.extend(["", "## Сглаживание при короткой истории", "",
                  "| Ставки клиента | Спорт на первом месте | Место целевого матча |",
                  "| ---: | --- | ---: |"])
    for row in report["cold_start"]:
        lines.append(f"| {row['size']} | {row['top_sport']} | {row['target_rank']} |")
    lines.extend(["", "Жаккар@5 — размер пересечения двух пятёрок, делённый на размер их объединения. "
                  "Задержка сверки задана расписанием симуляции. Она показывает интервал между получением "
                  "версии и контрольным пересчётом.", ""])
    return "\n".join(lines)
