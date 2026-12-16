"""Подтверждённые ставки, запросы и версии линии для проектной ВКР."""

import json
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from .experiment_data import TOURNAMENTS
from .ranking import CardVersion, RankingRequest, SessionAction, _utc, parse_catalog


@dataclass(frozen=True)
class ConfirmedBet:
    bet_id: str
    user_id: str
    event_id: str
    at: datetime


@dataclass(frozen=True)
class BetRequest:
    request_id: str
    ranking: RankingRequest
    line_order: tuple[str, ...] = ()


@dataclass(frozen=True)
class BetDataset:
    versions: tuple[CardVersion, ...]
    bets: tuple[ConfirmedBet, ...]
    requests: tuple[BetRequest, ...]
    start: datetime
    validation_start: datetime
    test_start: datetime
    end: datetime
    simulated_bets: bool = False

    def __post_init__(self):
        if not self.start < self.validation_start < self.test_start < self.end:
            raise ValueError("Границы обучения, настройки и теста должны строго возрастать")
        if self.test_start - self.start < timedelta(days=7):
            raise ValueError("Для отбора клиентов нужны данные как минимум за неделю до теста")
        if len({bet.bet_id for bet in self.bets}) != len(self.bets):
            raise ValueError("Идентификаторы ставок должны быть уникальны")
        if len({query.request_id for query in self.requests}) != len(self.requests):
            raise ValueError("Идентификаторы запросов должны быть уникальны")
        if len({(query.ranking.user_id, query.ranking.at)
                for query in self.requests}) != len(self.requests):
            raise ValueError("У клиента должен быть один запрос на каждый момент времени")
        if any(not self.start <= query.ranking.at < self.end for query in self.requests):
            raise ValueError("Время запроса находится за пределами эксперимента")


def _identifier(row, name):
    value = row[name]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} должен быть непустой строкой")
    return value


def _date(value):
    return _utc(datetime.fromisoformat(value))


def load_bet_dataset(path):
    if path.suffix.lower() == ".xlsx":
        from .bet_workbook import read_bet_workbook

        document = read_bet_workbook(path)
    else:
        with path.open(encoding="utf-8-sig") as file:
            document = json.load(file)
    bets = tuple(ConfirmedBet(
        _identifier(row, "bet_id"), _identifier(row, "user_id"),
        _identifier(row, "event_id"), _date(row["at"]),
    ) for row in document["bets"])
    requests = []
    for row in document["requests"]:
        at = datetime.fromisoformat(row["at"])
        offset = at.utcoffset()
        actions = tuple(SessionAction(
            _date(action["at"]), action.get("sport"), action.get("tournament"),
        ) for action in row.get("actions", ()))
        line_order = row.get("line_order", [])
        if (not isinstance(line_order, list) or
                any(not isinstance(item, str) or not item.strip() for item in line_order) or
                len(set(line_order)) != len(line_order)):
            raise ValueError("line_order должен содержать уникальные ID событий в порядке линии")
        requests.append(BetRequest(_identifier(row, "request_id"), RankingRequest(
            at, user_id=_identifier(row, "user_id"), session_id=_identifier(row, "session_id"),
            device=row.get("device"), actions=actions,
            local_utc_offset_minutes=row.get(
                "local_utc_offset_minutes", int(offset.total_seconds() // 60) if offset else 0,
            ),
        ), tuple(line_order)))
    return BetDataset(parse_catalog(document["versions"]), bets, tuple(requests),
                      *(_date(document[key]) for key in ("start", "validation_start", "test_start", "end")),
                      simulated_bets=document.get("simulated_bets") is True)


CONTEXT_STRENGTH = {"no-context": 0.0, "weak-context": 0.25, "context": 1.0}


def synthetic_bet_dataset(seed, scenario, *, test_weeks=1):
    """Синтетическая линия с мультиспортивными историями и тремя сценариями выбора."""
    rng = random.Random(seed)
    start = datetime(2026, 9, 7, tzinfo=timezone.utc)
    versions, bets, requests = [], [], []
    profiles = [f"client-{index + 1:02}" for index in range(10)]
    days = max(35, 27 + 7 * test_weeks)
    strength = CONTEXT_STRENGTH[scenario]
    for day in range(days):
        date = start + timedelta(days=day)
        cards = tuple(CardVersion(
            f"{day:02}-{slot:02}", sport, tournament, f"Синтетическое событие {day + 1}.{slot + 1}",
            ("Участник 1", "Участник 2"), date + timedelta(hours=19, minutes=5 * slot), date,
        ) for slot, (sport, tournament) in enumerate(TOURNAMENTS * 4))
        versions.extend(cards)
        for index, user in enumerate(profiles):
            preferred = {TOURNAMENTS[index % len(TOURNAMENTS)][0],
                         TOURNAMENTS[(index + 2) % len(TOURNAMENTS)][0]}
            favorite_cards = [card for card in cards if card.sport in preferred]
            for slot in range(16 if index < 8 else 4):
                card = rng.choice(favorite_cards)
                bets.append(ConfirmedBet(f"history-{day}-{index}-{slot}", user, card.event_id,
                                         date + timedelta(hours=8, minutes=slot)))
            for visit in range(2):
                key = f"{day}-{index}-{visit}"
                at = date + timedelta(hours=12 + visit * 4, minutes=index)
                device = rng.choice(("mobile", "desktop"))
                hint = rng.choice(cards)
                action = SessionAction(at - timedelta(minutes=2), hint.sport, hint.tournament)
                actions = (action,) if rng.random() < 0.8 else ()
                requests.append(BetRequest(key, RankingRequest(
                    at, user_id=user, session_id=key, device=device,
                    local_utc_offset_minutes=180, actions=actions,
                )))
                if rng.random() < 0.1:
                    continue
                weights = []
                for card in cards:
                    weight = 1 + 3 * (card.sport in preferred)
                    weight += strength * (
                        19 * bool(actions and card.tournament == hint.tournament)
                        + 3 * (visit == 1 and card.sport == "Баскетбол")
                        + 2 * (device == "mobile" and card.sport == "Теннис")
                    )
                    weights.append(weight)
                chosen, = rng.choices(cards, weights, k=1)
                bets.append(ConfirmedBet(f"target-{key}", user, chosen.event_id,
                                         at + timedelta(minutes=4)))
    return BetDataset(tuple(versions), tuple(bets), tuple(requests), start,
                      start + timedelta(days=20), start + timedelta(days=27),
                      start + timedelta(days=days), simulated_bets=True)
