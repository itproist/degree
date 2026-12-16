"""Проверка восстановления кандидатов и целевой ставки на отдельных запросах."""

from datetime import timedelta

from .bet_evaluation import HALF_LIVES, _cohort, _label
from .bet_ranking import REFERENCE, BetIndex, build_features, recommend, recorded_positions
from .ranking import catalog_snapshot


def inspect_requests(data, request_ids, *, window_minutes, half_life=HALF_LIVES[1]):
    queries = {query.request_id: query for query in data.requests}
    missing = [request_id for request_id in request_ids if request_id not in queries]
    if missing:
        raise ValueError(f"Неизвестные ID запросов: {', '.join(missing)}")
    index = BetIndex(data.bets)
    all_users = {row.ranking.user_id for row in data.requests}
    cohort = _cohort(data, index)
    labels, _ = _label(data, index, all_users, timedelta(minutes=window_minutes))
    labeled = {row.request_id: row.target_bet for rows in labels.values() for row in rows}
    results = []
    for request_id in request_ids:
        query = queries[request_id]
        request = query.ranking
        cards = build_features(data.versions, request, index, half_life)
        history = index.before(request.user_id, request.at)
        bet = labeled.get(request_id)
        target = bet.event_id if bet else None
        snapshot, excluded = catalog_snapshot(data.versions, request.at)
        eligible_by_id = {card.event_id: card for card in snapshot}
        excluded_by_id = {entry.card.event_id: entry.reason for entry in excluded}
        order = recommend(cards, {REFERENCE: None}, line_order=query.line_order, limit=len(cards))[REFERENCE]
        results.append({
            "request_id": request_id, "user_id": request.user_id,
            "at": request.at.isoformat(), "in_test_cohort": request.user_id in cohort,
            "device": request.device, "local_utc_offset_minutes": request.local_utc_offset_minutes,
            "prior_actions": [{"at": action.at.isoformat(), "sport": action.sport,
                               "tournament": action.tournament}
                              for action in request.actions if action.at < request.at and action.sport],
            "prior_bets": len(history),
            "reference": "recorded_order" if recorded_positions(cards, query.line_order) else "popularity",
            "target_event_id": target,
            "target_bet_id": bet.bet_id if bet else None,
            "target_bet_at": bet.at.isoformat() if bet else None,
            "target_available": target is not None and any(item.card.event_id == target for item in cards),
            "target_line_status": excluded_by_id.get(target, eligible_by_id[target].status
                                                     if target in eligible_by_id else None),
            "candidates": [{
                "event_id": item.card.event_id, "title": item.card.title,
                "received_at": item.card.received_at.isoformat(),
                "starts_at": item.card.starts_at.isoformat(),
                "prior_bets_24h": index.popularity(item.card.event_id, request.at),
                "base_features": item.base_features, "context_features": item.context_features,
            } for item in cards],
            "reference_order": [item.card.event_id for item in order],
        })
    return {"window_minutes": window_minutes, "half_life_days": half_life, "requests": results}
