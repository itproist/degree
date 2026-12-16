"""Синтетический календарь и журнал сессий для офлайн-эксперимента."""

import json
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .ranking import CardVersion, RankingRequest, SessionAction


SCENARIOS = ("context", "no-context", "seasonal", "noise")
DATA_VERSION = "synthetic-sessions-v1"
START = datetime(2026, 9, 7, tzinfo=timezone.utc)
TOURNAMENTS = (
    ("Футбол", "Кубок Севера"),
    ("Футбол", "Лига Юга"),
    ("Хоккей", "Зимний кубок"),
    ("Хоккей", "Городская лига"),
    ("Баскетбол", "Лига Востока"),
    ("Теннис", "Открытый кубок"),
)


def _with_offset(at: datetime) -> datetime:
    if at.utcoffset() is None:
        raise ValueError("Для даты журнала требуется смещение относительно UTC")
    return at.astimezone(timezone.utc)


@dataclass(frozen=True)
class LoggedRequest:
    request_id: str
    ranking: RankingRequest
    session_end: datetime
    catalog_version: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "session_end", _with_offset(self.session_end))
        if self.ranking.session_id is None or self.session_end <= self.ranking.at:
            raise ValueError("У запроса должна быть сессия с датой окончания после запроса")


@dataclass(frozen=True)
class Interaction:
    request_id: str
    event_id: str
    kind: str
    at: datetime
    position: int | None = None
    source: str = "feed"

    def __post_init__(self):
        object.__setattr__(self, "at", _with_offset(self.at))
        if self.kind not in {"impression", "open"}:
            raise ValueError("Поддерживаются только показы и открытия")
        if self.kind == "impression" and (self.position is None or self.position < 1):
            raise ValueError("Для показа требуется положительная позиция")


@dataclass(frozen=True)
class Dataset:
    versions: tuple[CardVersion, ...]
    requests: tuple[LoggedRequest, ...]
    interactions: tuple[Interaction, ...]
    start: datetime
    end: datetime

    def __post_init__(self):
        object.__setattr__(self, "start", _with_offset(self.start))
        object.__setattr__(self, "end", _with_offset(self.end))
        if self.end <= self.start:
            raise ValueError("Период журнала должен иметь положительную длительность")
        if len({item.request_id for item in self.requests}) != len(self.requests):
            raise ValueError("Идентификаторы запросов должны быть уникальны")
        if any(not self.start <= item.ranking.at < self.end for item in self.requests):
            raise ValueError("Время запроса находится за пределами периода журнала")


def _synthetic_calendar(days):
    versions, daily = [], []
    for day in range(days):
        date = START + timedelta(days=day)
        cards = []
        for slot in range(24):
            sport, tournament = TOURNAMENTS[slot % len(TOURNAMENTS)]
            fields = {
                "event_id": f"{day:03}-{slot:02}",
                "sport": sport,
                "tournament": tournament,
                "title": f"Учебное событие {day + 1}.{slot + 1}",
                "participants": ("Участник 1", "Участник 2"),
                "starts_at": date + timedelta(hours=12 + slot // 3),
            }
            scheduled = CardVersion(**fields, received_at=date)
            live = CardVersion(**fields, received_at=scheduled.starts_at, status="live")
            finished = CardVersion(
                **fields, received_at=scheduled.starts_at + timedelta(hours=2), status="finished",
            )
            cards.append((scheduled, live, finished))
            versions.extend(cards[-1])
        daily.append(cards)
    return tuple(versions), daily


def _pick_target(rng, visible, scenario, preferred, local_hour, device, at, day):
    if scenario == "noise" or (scenario in {"context", "seasonal"} and rng.random() < 0.10):
        return rng.choice(visible)
    peak = TOURNAMENTS[(day // 7) % len(TOURNAMENTS)][1]
    weights = []
    for card in visible:
        hours = abs((card.starts_at - at).total_seconds()) / 3600
        weight = 1.0 + 1.5 / (1.0 + hours)
        if scenario in {"context", "seasonal"}:
            weight += 10.0 * (card.tournament == preferred)
            weight += 3.0 * (local_hour >= 18) / (1.0 + hours)
            weight += 3.0 * (device == "mobile" and card.status == "live")
        if scenario == "seasonal":
            weight += 9.0 * (card.tournament == peak)
        weights.append(weight)
    return rng.choices(visible, weights=weights, k=1)[0]


def generate_dataset(*, seed: int = 42, scenario: str = "context", days: int = 70) -> Dataset:
    """Сгенерировать восемь сессий в день с независимым выбором видимых карточек."""
    if scenario not in SCENARIOS or days < 1:
        raise ValueError("Укажите поддерживаемый сценарий и положительное число дней")
    rng = random.Random(seed)
    versions, daily = _synthetic_calendar(days)
    requests, interactions = [], []
    for day, daily_versions in enumerate(daily):
        date = START + timedelta(days=day)
        for visit in range(8):
            session = f"session-{day}-{visit}"
            user = f"user-{rng.randrange(28)}"
            device = rng.choice(("mobile", "desktop", "tablet"))
            offset = rng.choice((0, 120, 180))
            sport, preferred = rng.choice(TOURNAMENTS)
            session_start = date + timedelta(hours=11 + visit, minutes=rng.randrange(15))
            for sequence in range(2):
                at = session_start + timedelta(minutes=3 * sequence)
                actions = (SessionAction(at - timedelta(seconds=10), sport, preferred),) if sequence else ()
                request_id = f"{session}-{sequence}"
                request = RankingRequest(at, user_id=user, device=device, actions=actions,
                                         local_utc_offset_minutes=offset, session_id=session)
                requests.append(LoggedRequest(
                    request_id, request, session_start + timedelta(minutes=8), DATA_VERSION,
                ))
                snapshot = [max((card for card in history if card.received_at <= at),
                                key=lambda card: card.received_at) for history in daily_versions]
                eligible = [card for card in snapshot if card.status in {"scheduled", "live"}]
                visible = rng.sample(eligible, min(16, len(eligible)))
                positions = {card.event_id: position for position, card in enumerate(visible, start=1)}
                interactions.extend(Interaction(
                    request_id, card.event_id, "impression", at + timedelta(seconds=position),
                    position,
                ) for position, card in enumerate(visible, start=1))
                if visible and rng.random() < 0.85:
                    target = _pick_target(rng, visible, scenario, preferred if sequence else None,
                                          (at + timedelta(minutes=offset)).hour, device, at, day)
                    interactions.append(Interaction(
                        request_id, target.event_id, "open",
                        at + timedelta(seconds=rng.randrange(20, 155)), positions[target.event_id],
                    ))
    return Dataset(versions, tuple(requests), tuple(interactions), START,
                   START + timedelta(days=days))




def load_dataset(path: str | Path) -> Dataset:
    """Прочитать журнал в формате, который сохраняет команда эксперимента."""
    with Path(path).open(encoding="utf-8-sig") as file:
        document = json.load(file)
    versions = tuple(CardVersion(**{
        **row,
        "starts_at": datetime.fromisoformat(row["starts_at"]),
        "received_at": datetime.fromisoformat(row["received_at"]),
    }) for row in document["versions"])
    requests = []
    for row in document["requests"]:
        fields = row["ranking"]
        request = RankingRequest(**{
            **fields,
            "at": datetime.fromisoformat(fields["at"]),
            "actions": tuple(SessionAction(**{
                **action, "at": datetime.fromisoformat(action["at"]),
            }) for action in fields["actions"]),
        })
        requests.append(LoggedRequest(**{
            **row, "ranking": request, "session_end": datetime.fromisoformat(row["session_end"]),
        }))
    interactions = tuple(Interaction(**{
        **row, "at": datetime.fromisoformat(row["at"]),
    }) for row in document["interactions"])
    return Dataset(versions, tuple(requests), interactions,
                   datetime.fromisoformat(document["start"]), datetime.fromisoformat(document["end"]))
