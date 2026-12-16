"""Независимые граничные проверки общей и персональной линии."""

from bisect import bisect_left
from dataclasses import replace
from datetime import timedelta

from .bet_ranking import REFERENCE, BetIndex, build_features, recommend
from .line_replay import _availability, _version
from .ranking import _snapshot


SECOND = timedelta(seconds=1)


def _point(versions, origin, index, card, at, user, expected, label, blocked=()):
    known = {version.event_id: version for version in _snapshot(versions, at)}
    request = replace(origin, at=at, user_id=user)
    candidates = build_features(versions, request, index, 30, visible_events=known.keys() - set(blocked))
    order = recommend(candidates, {REFERENCE: None}, limit=len(candidates))[REFERENCE]
    target_rank = next((item.position for item in order if item.card.event_id == card.event_id), None)
    version = known[card.event_id]
    return {
        "label": label, "at": at.isoformat(), "user_id": user, "expected": expected,
        "in_candidates": target_rank is not None, "rank": target_rank, "candidate_count": len(candidates),
        "version_received_at": version.received_at.isoformat(), "starts_at": version.starts_at.isoformat(),
        "status": version.status, "available_in_version": version.available,
        "reason": _availability(version, at, blocked),
        "top": [{"event_id": item.card.event_id, "title": item.card.title} for item in order[:5]],
    }


def _result(name, card, points, *, timeline=None):
    previous = set()
    for point in points:
        current = {item["event_id"] for item in point["top"]}
        point["new_in_top"] = [item["title"] for item in point["top"]
                               if previous and item["event_id"] not in previous]
        previous = current
        point["passed"] = point["in_candidates"] == point["expected"]
    return {"check": name, "event_id": card.event_id, "title": card.title,
            "timeline": timeline, "points": points, "passed": all(item["passed"] for item in points)}


def check_line(data, request_id, *, copied_versions=None):
    query = next((item for item in data.requests if item.request_id == request_id), None)
    if query is None:
        raise ValueError(f"Запрос {request_id} отсутствует в журнале")
    origin = query.ranking
    at = origin.at
    origin = replace(origin, actions=tuple(action for action in origin.actions if action.at < at))
    clients = sorted({item.ranking.user_id for item in data.requests} - {origin.user_id})
    if not clients:
        raise ValueError("Для проверки персональной доступности нужны два разных клиента")
    control = clients[0]
    all_bets = BetIndex(data.bets).bets
    index = BetIndex(all_bets[:bisect_left(all_bets, at, key=lambda bet: bet.at)])
    candidates = build_features(data.versions, origin, index, 30)
    order = recommend(candidates, {REFERENCE: None}, limit=len(candidates))[REFERENCE]
    if not order:
        raise ValueError("Для контрольных проверок нужны доступные предматчевые события")

    started = order[0].card
    start = started.starts_at
    startup = _result("Матч уже начался", started, [
        _point(data.versions, origin, index, started, start - SECOND, origin.user_id, True, "За секунду до старта"),
        _point(data.versions, origin, index, started, start, origin.user_id, False, "Ровно в момент старта"),
        _point(data.versions, origin, index, started, start + SECOND, origin.user_id, False, "Через секунду"),
    ])

    effective = at + timedelta(minutes=20)
    received = effective + timedelta(minutes=10)
    before_delivery = build_features(data.versions, replace(origin, at=received - SECOND), index, 30)
    before_top = recommend(before_delivery, {REFERENCE: None})[REFERENCE]
    late = next((item.card for item in before_top if item.card.starts_at > received + SECOND), None)
    if late is None:
        raise ValueError("Для проверки задержки нужен матч в топ-5 непосредственно до получения версии")
    update = replace(late, received_at=received, available=False)
    if copied_versions is not None:
        update = next((version for version in copied_versions if version == update), None)
        if update is None:
            raise ValueError("В аналитической книге отсутствует контрольная запоздавшая версия")
    late_calendar = (*data.versions, update)
    late_points = []
    for moment, expected, label in (
        (effective - SECOND, True, "Перед изменением у источника"),
        (received - SECOND, True, "Источник снял матч, версия ещё в пути"),
        (received, False, "Ровно при получении версии"),
        (received + SECOND, False, "Через секунду после получения"),
    ):
        point = _point(late_calendar, origin, index, late, moment, origin.user_id, expected, label)
        point["available_at_source"] = moment < effective
        point["outdated_against_source"] = point["in_candidates"] and not point["available_at_source"]
        late_points.append(point)
    delayed = _result("Обновление запоздало", late, late_points, timeline={
        "effective_at": effective.isoformat(), "received_at": received.isoformat(),
        "feed_delay_seconds": int((received - effective).total_seconds()),
    })

    restricted = next((item.card for item in order if item.card.event_id != late.event_id), late)
    permissions = {origin.user_id: {restricted.event_id}}
    access = _result("Доступность разная для клиентов", restricted, [
        _point(data.versions, origin, index, restricted, at, origin.user_id, True, "Тот же профиль без ограничения"),
        _point(data.versions, origin, index, restricted, at, origin.user_id, False, "Профиль с ограничением",
               permissions[origin.user_id]),
        _point(data.versions, origin, index, restricted, at, control, True, "Контрольный профиль"),
    ])
    # Check that the fixtures actually exercise the intended difference, not just removal.
    starts_under_scheduled_flag = all(point["status"] == "scheduled" and point["available_in_version"]
                                      for point in startup["points"])
    startup["passed"] = startup["passed"] and starts_under_scheduled_flag
    delayed["passed"] = delayed["passed"] and late_points[1]["outdated_against_source"] and bool(
        late_points[2]["new_in_top"]
    )
    access["passed"] = access["passed"] and access["points"][2]["candidate_count"] - access["points"][1]["candidate_count"] == 1
    return {"request_id": request_id, "source": "смоделированные условия на исходном журнале Excel",
            "new_version": _version(update), "checks": [startup, delayed, access]}
