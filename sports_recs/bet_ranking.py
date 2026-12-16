"""Признаки истории ставок и контекста для консольного ранжировщика."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import timedelta
from math import log1p

from .ranking import Candidate, _order, catalog_snapshot, score_candidates


TOP_K = 5
POPULARITY = {"popularity": 1.0}
HISTORY = {"popularity": 0.7, "sport_history": 0.9, "tournament_history": 1.2,
           "near_start": 0.3}
CONTEXT = {**HISTORY, "session_sport": 1.0, "session_tournament": 2.0,
           "hour_affinity": 0.6, "weekday_affinity": 0.4}
RULES = {
    "popularity": ("base_features", POPULARITY),
    "history_rule": ("base_features", HISTORY),
    "context_rule": ("context_features", CONTEXT),
}
REFERENCE = "line_or_popularity"

CONTEXT_GROUPS = {
    "time": ("hour_affinity", "weekday_affinity", "hour_sport:", "weekday_sport:"),
    "device": ("device_sport:",),
    "actions": ("session_sport", "session_tournament"),
}


class BetIndex:
    def __init__(self, bets):
        self.by_user = defaultdict(list)
        self.by_event = defaultdict(list)
        self.bets = tuple(sorted(bets, key=lambda row: (row.at, row.bet_id)))
        for bet in self.bets:
            self.by_user[bet.user_id].append(bet)
            self.by_event[bet.event_id].append(bet.at)

    def before(self, user_id, at):
        history = self.by_user.get(user_id, ())
        return history[:bisect_left(history, at, key=lambda bet: bet.at)]

    def next_bet(self, user_id, at, stop):
        history = self.by_user.get(user_id, ())
        index = bisect_right(history, at, key=lambda bet: bet.at)
        if index < len(history) and history[index].at < stop:
            return history[index]
        return None

    def popularity(self, event_id, at):
        times = self.by_event.get(event_id, ())
        return bisect_left(times, at) - bisect_left(times, at - timedelta(hours=24))


def build_features(calendar, request, index, half_life, *, history_calendar=(), analysis=False,
                   visible_events=None, history_override=None):
    eligible, excluded = catalog_snapshot(calendar, request.at)
    historic, historic_excluded = catalog_snapshot(history_calendar, request.at)
    known = {card.event_id: card for card in historic}
    known.update((entry.card.event_id, entry.card) for entry in historic_excluded)
    known.update((card.event_id, card) for card in eligible)
    known.update((entry.card.event_id, entry.card) for entry in excluded)
    cards = [card for card in eligible if card.status == "scheduled" and card.starts_at > request.at]
    if visible_events is not None:
        cards = [card for card in cards if card.event_id in visible_events]
    sport, tournament, hour, weekday = Counter(), Counter(), Counter(), Counter()
    offset = request.local_utc_offset_minutes
    local = request.at + timedelta(minutes=offset or 0)
    bucket = local.hour // 6
    history = index.before(request.user_id, request.at)
    if history_override is not None:
        history = tuple(bet for bet in history_override if bet.user_id == request.user_id and bet.at < request.at)
    for bet in history:
        card = known.get(bet.event_id)
        if card is None:
            continue
        weight = 2 ** (-(request.at - bet.at).total_seconds() / (half_life * 86400))
        sport[card.sport] += weight
        tournament[card.sport, card.tournament] += weight
        if offset is not None:
            bet_local = bet.at + timedelta(minutes=offset)
            if bet_local.hour // 6 == bucket:
                hour[card.sport] += weight
            if bet_local.weekday() == local.weekday():
                weekday[card.sport] += weight

    action_sport, action_tournament = Counter(), Counter()
    for action in request.actions:
        if action.at >= request.at or not action.sport:
            continue
        weight = 2 ** (-(request.at - action.at).total_seconds() / (15 * 60))
        action_sport[action.sport] += weight
        action_tournament[action.sport, action.tournament] += weight

    candidates = []
    for card in cards:
        key = card.sport, card.tournament
        hours = (card.starts_at - request.at).total_seconds() / 3600
        base = {
            "popularity": log1p(index.popularity(card.event_id, request.at)),
            "near_start": 1 / (1 + hours),
            "sport_history": log1p(sport[card.sport]),
            "tournament_history": log1p(tournament[key]),
        }
        context = {
            **base,
            "session_sport": log1p(action_sport[card.sport]),
            "session_tournament": log1p(action_tournament[key]),
            "hour_affinity": hour[card.sport] / (1 + sport[card.sport]),
            "weekday_affinity": weekday[card.sport] / (1 + sport[card.sport]),
        }
        if offset is not None:
            context[f"hour_sport:{bucket}:{card.sport}"] = 1.0
            context[f"weekday_sport:{local.weekday()}:{card.sport}"] = 1.0
        if request.device:
            context[f"device_sport:{request.device}:{card.sport}"] = 1.0
        candidates.append(Candidate(card, base, context, profile=request.user_id))
    if analysis and candidates:
        from .analysis_models import sport_probabilities

        probabilities = sport_probabilities(known, index.bets, history, request.at, sport, action_sport)
        # Only signals for sports that can affect this request contribute to the weight.
        candidate_sports = sorted({candidate.card.sport for candidate in candidates})
        evidence = sum(action_sport[sport] for sport in candidate_sports)
        candidates = [replace(candidate, interest=probabilities[candidate.card.sport],
                              session_evidence=evidence) for candidate in candidates]
    return tuple(candidates)


def recorded_positions(candidates, line_order):
    positions = {event_id: rank for rank, event_id in enumerate(line_order, 1)}
    return positions if candidates and all(item.card.event_id in positions for item in candidates) else {}


def recommend(candidates, models, *, limit=TOP_K, line_order=()):
    from .tree_ranker import tree_scores

    orders = {}
    for name, model in models.items():
        if name == REFERENCE:
            positions = recorded_positions(candidates, line_order)
            if positions:
                orders[name] = _order((item.card for item in candidates),
                                      {key: -rank for key, rank in positions.items()}, limit)
            else:
                orders[name] = score_candidates(candidates, "base_features", POPULARITY, limit)
        elif isinstance(model, dict):
            if model["kind"] == "pairlogit_trees":
                scores = tree_scores(candidates, model)
            else:
                from .analysis_models import analytical_scores

                scores = analytical_scores(candidates, model)
            orders[name] = _order((item.card for item in candidates), scores, limit)
        else:
            feature_set, weights = model
            orders[name] = score_candidates(candidates, feature_set, weights, limit)
    return orders
