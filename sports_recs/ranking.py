"""Снимок каталога и ранжирование спортивных событий."""

import argparse
import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import isfinite, log1p
from pathlib import Path


def _utc(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("Для даты требуется смещение относительно UTC")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True)
class CardVersion:
    event_id: str
    sport: str
    tournament: str
    title: str
    participants: tuple[str, ...]
    starts_at: datetime
    received_at: datetime
    status: str = "scheduled"
    available: bool = True
    kind: str = "event"
    format: str = "team"

    def __post_init__(self):
        object.__setattr__(self, "starts_at", _utc(self.starts_at))
        object.__setattr__(self, "received_at", _utc(self.received_at))
        object.__setattr__(self, "participants", tuple(self.participants))


@dataclass(frozen=True)
class Opening:
    event_id: str
    at: datetime
    user_id: str | None = None
    session_id: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "at", _utc(self.at))


@dataclass(frozen=True)
class SessionAction:
    at: datetime
    sport: str | None = None
    tournament: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "at", _utc(self.at))


@dataclass(frozen=True)
class RankingRequest:
    at: datetime
    k: int = 10
    user_id: str | None = None
    device: str | None = None
    actions: tuple[SessionAction, ...] = ()
    local_utc_offset_minutes: int | None = None
    session_id: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "at", _utc(self.at))
        object.__setattr__(self, "actions", tuple(self.actions))
        minutes = self.local_utc_offset_minutes
        if minutes is not None and not -1440 < minutes < 1440:
            raise ValueError("Смещение местного времени должно быть меньше суток")
        if self.k < 0:
            raise ValueError("Число мест должно быть неотрицательным")


@dataclass(frozen=True)
class RatedCard:
    card: CardVersion
    score: float
    position: int


@dataclass(frozen=True)
class ExcludedCard:
    card: CardVersion
    reason: str


@dataclass(frozen=True)
class Candidate:
    card: CardVersion
    base_features: dict[str, float]
    context_features: dict[str, float]
    interest: tuple[float, float, float] | None = None
    profile: str | None = None
    session_evidence: float = 0.0


@dataclass(frozen=True)
class RankingResult:
    popularity: tuple[RatedCard, ...]
    base: tuple[RatedCard, ...]
    excluded: tuple[ExcludedCard, ...]
    candidates: tuple[Candidate, ...]
    context: tuple[RatedCard, ...]
    model_versions: dict[str, str]


def _snapshot(versions, at):
    latest = {}
    known_versions = {}
    for card in versions:
        if card.received_at > at:
            continue
        key = (card.event_id, card.received_at)
        if known_versions.setdefault(key, card) != card:
            raise ValueError(f"Разные версии карточки {card.event_id} получены одновременно")
        previous = latest.get(card.event_id)
        if previous is None or card.received_at > previous.received_at:
            latest[card.event_id] = card
    return tuple(latest[event_id] for event_id in sorted(latest))


def _exclusion_reason(card):
    if card.kind != "event":
        return "season_outcome" if card.kind == "season_outcome" else "unsupported_kind"
    if not card.available:
        return "unavailable"
    if card.status not in {"scheduled", "live"}:
        return "ineligible_status"
    return None


def catalog_snapshot(versions, at):
    """Разделить последние известные версии по доступности для выдачи."""
    eligible, excluded = [], []
    for card in _snapshot(versions, at):
        reason = _exclusion_reason(card)
        if reason is None:
            eligible.append(card)
        else:
            excluded.append(ExcludedCard(card, reason))
    return tuple(eligible), tuple(excluded)


def _order(cards, scores, k):
    ordered = sorted(cards, key=lambda card: (
        -scores[card.event_id], card.starts_at, card.event_id,
    ))
    return tuple(RatedCard(card, scores[card.event_id], position)
                 for position, card in enumerate(ordered[:k], start=1))


_BASE_RULE = {
    "popularity": 1.0,
    "starts_soon": 0.25,
    "is_live": 0.25,
    "prior_sport": 0.5,
    "prior_tournament": 0.75,
}
_CONTEXT_RULE = {
    **_BASE_RULE,
    "session_sport_match": 2.0,
    "session_tournament_match": 3.0,
    "evening_near_start": 0.10,
    "mobile_live": 0.10,
}

TIME_SPORT_PREFIX = "evening_sport:"
DEVICE_SPORT_PREFIX = "mobile_sport:"

BASE_FEATURE_NAMES = frozenset(_BASE_RULE) | {"participant_count"}
CONTEXT_FEATURE_NAMES = BASE_FEATURE_NAMES | _CONTEXT_RULE.keys()


def _features(card, request, popularity, prior_sport, prior_tournament, last_action):
    hours_until_start = (card.starts_at - request.at).total_seconds() / 3600
    base = {
        "popularity": log1p(popularity),
        "starts_soon": 1.0 / (1.0 + abs(hours_until_start)),
        "is_live": float(card.status == "live"),
        "participant_count": float(len(card.participants)),
        "prior_sport": log1p(prior_sport),
        "prior_tournament": log1p(prior_tournament),
    }
    evening = False
    if request.local_utc_offset_minutes is not None:
        local = request.at + timedelta(minutes=request.local_utc_offset_minutes)
        evening = local.hour >= 18
    tournament_match = last_action is not None and last_action.tournament == card.tournament
    context = {
        **base,
        "session_sport_match": float(last_action is not None and last_action.sport == card.sport),
        "session_tournament_match": float(
            tournament_match and last_action.sport in (None, card.sport)
        ),
        "evening_near_start": evening * base["starts_soon"],
        "mobile_live": (request.device == "mobile") * base["is_live"],
        f"{TIME_SPORT_PREFIX}{card.sport}": float(evening),
        f"{DEVICE_SPORT_PREFIX}{card.sport}": float(request.device == "mobile"),
    }
    return Candidate(card, base, context)


def score_candidates(candidates, feature_set, weights, k):
    """Ранжировать кандидатов по весам из указанного набора признаков."""
    scores = {
        item.card.event_id: sum(value * weights.get(name, 0.0)
                                for name, value in getattr(item, feature_set).items())
        for item in candidates
    }
    if not all(map(isfinite, scores.values())):
        raise ArithmeticError("Модель вернула неконечную оценку")
    return _order((item.card for item in candidates), scores, k)


def _opening_counts(openings, request, known_cards):
    popularity, sports, tournaments = Counter(), Counter(), Counter()
    window_start = request.at - timedelta(hours=24)
    for opening in openings:
        if opening.at >= request.at:
            continue
        if opening.at >= window_start:
            popularity[opening.event_id] += 1
        if request.user_id is None or opening.user_id != request.user_id:
            continue
        if request.session_id is not None and opening.session_id == request.session_id:
            continue
        card = known_cards.get(opening.event_id)
        if card is not None:
            sports[card.sport] += 1
            tournaments[card.sport, card.tournament] += 1
    return popularity, sports, tournaments


def rank(
    versions: Iterable[CardVersion],
    request: RankingRequest,
    openings: Iterable[Opening] = (),
    *,
    base_weights: Mapping[str, float] | None = None,
    context_weights: Mapping[str, float] | None = None,
) -> RankingResult:
    """Вернуть три выдачи и признаки из общего снимка на момент запроса."""
    cards, excluded = catalog_snapshot(versions, request.at)
    known_cards = {card.event_id: card for card in cards}
    known_cards.update((item.card.event_id, item.card) for item in excluded)
    counts, sports, tournaments = _opening_counts(openings, request, known_cards)
    last_action = max(
        (action for action in request.actions
         if action.at < request.at and (action.sport or action.tournament)),
        key=lambda action: (action.at, action.sport or "", action.tournament or ""),
        default=None,
    )

    candidates = tuple(
        _features(card, request, counts[card.event_id], sports[card.sport],
                  tournaments[card.sport, card.tournament], last_action)
        for card in cards
    )
    base_rule = _BASE_RULE if base_weights is None else base_weights
    context_rule = _CONTEXT_RULE if context_weights is None else context_weights
    popularity = _order(cards, {card.event_id: float(counts[card.event_id])
                                for card in cards}, request.k)
    base = score_candidates(candidates, "base_features", base_rule, request.k)
    context = score_candidates(candidates, "context_features", context_rule, request.k)
    return RankingResult(
        popularity=popularity,
        base=base,
        excluded=excluded,
        candidates=candidates,
        context=context,
        model_versions={
            "popularity": "popularity-24h-v1",
            "base": "base-rule-v1" if base_weights is None else "base-weights-v1",
            "context": "context-rule-v1" if context_weights is None else "context-weights-v1",
        },
    )


def parse_catalog(rows: object) -> tuple[CardVersion, ...]:
    """Проверить и разобрать записи каталога из JSON."""
    if not isinstance(rows, list):
        raise ValueError("Каталог должен быть массивом версий карточек")
    versions = []
    for index, row in enumerate(rows, start=1):
        try:
            if not isinstance(row["participants"], list) or not all(
                isinstance(participant, str) for participant in row["participants"]
            ):
                raise ValueError("участники должны быть массивом строк")
            if not isinstance(row.get("available", True), bool):
                raise ValueError("доступность должна быть логическим значением")
            versions.append(CardVersion(**{
                **row,
                "starts_at": datetime.fromisoformat(row["starts_at"]),
                "received_at": datetime.fromisoformat(row["received_at"]),
            }))
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Ошибка каталога в записи {index} ({error})") from error
    return tuple(versions)


def load_catalog(path: str | Path) -> tuple[CardVersion, ...]:
    """Прочитать массив версий карточек из JSON."""
    with Path(path).open(encoding="utf-8-sig") as file:
        return parse_catalog(json.load(file))


SAMPLE_AT = datetime.fromisoformat("2026-12-16T18:00:00+03:00")


def sample_catalog() -> tuple[CardVersion, ...]:
    """Загрузить синтетический календарь для демонстрации."""
    return load_catalog(Path(__file__).with_name("sample_catalog.json"))


_EXCLUSION_LABELS = {
    "season_outcome": "итог сезона",
    "unsupported_kind": "тип карточки вне выдачи",
    "unavailable": "карточка недоступна",
    "ineligible_status": "статус вне выдачи",
}


def main():
    parser = argparse.ArgumentParser(description="Сравнить выдачи спортивных событий")
    parser.add_argument("--catalog", type=Path, help="Путь к каталогу JSON")
    parser.add_argument("--at", type=datetime.fromisoformat, default=SAMPLE_AT,
                        help="Время запроса ISO 8601 со смещением")
    parser.add_argument("--session", choices=("none", "football", "hockey"), default="none",
                        help="Демонстрационная сессия без действий, с футболом или с хоккеем")
    parser.add_argument("--k", type=int, default=10, help="Число мест в каждой выдаче")
    args = parser.parse_args()
    sport = {"football": "Футбол", "hockey": "Хоккей"}.get(args.session)
    try:
        actions = (SessionAction(args.at - timedelta(minutes=1), sport=sport),) if sport else ()
        calendar = load_catalog(args.catalog) if args.catalog else sample_catalog()
        offset = args.at.utcoffset()
        minutes = int(offset.total_seconds() // 60) if offset is not None else None
        result = rank(calendar, RankingRequest(args.at, k=args.k, actions=actions,
                                              local_utc_offset_minutes=minutes))
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Каталог: {args.catalog or 'синтетический'}")
    print(f"Момент запроса: {args.at.isoformat()}")
    print(f"Действие сессии: {sport or 'нет'}")
    print("Открытий за 24 часа нет. Выдача по популярности упорядочена по расписанию.")
    for label, cards in (
        ("Популярность", result.popularity),
        ("Базовое правило", result.base),
        ("Контекстное правило", result.context),
    ):
        print(f"\n{label}")
        if not cards:
            print("Нет событий для показа.")
        for item in cards:
            print(f"{item.position}. {item.card.title} ({item.card.tournament}) — {item.score:.3f}")
    for item in result.excluded:
        print(f"Исключена карточка «{item.card.title}» ({_EXCLUSION_LABELS[item.reason]}).")


if __name__ == "__main__":
    main()
