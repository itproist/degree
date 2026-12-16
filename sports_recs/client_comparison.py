"""Оценка готовых моделей на реальных матчах и смоделированном выборе."""

import json
import random
from datetime import datetime, timedelta

from .bet_data import ConfirmedBet, load_bet_dataset
from .bet_evaluation import Example, LabeledQuery, ranking_metrics, reference_distribution, score_examples
from .bet_ranking import TOP_K, BetIndex, build_features
from .bet_report import MODEL_NAMES
from .public_feed import load_public_schedule
from .ranking import RankingRequest, SessionAction, catalog_snapshot


SECTION = "## Сравнение моделей на смоделированном выборе"
SEED = 42
CHOICE_PROBABILITIES = {"session_tournament": 0.6, "historical_sport": 0.3, "all_events": 0.1}
CHOICE_LABELS = {
    "session_tournament": "Турнир из действия в сессии",
    "historical_sport": "Самый частый вид спорта в истории",
    "all_events": "Весь список кандидатов",
}


def _read(path):
    with path.open(encoding="utf-8-sig") as file:
        return json.load(file)


def _simulate(profiles, cards):
    rng = random.Random(SEED)
    choices = []
    for profile in profiles:
        session = profile["session"]
        counts = profile["synthetic_bets_by_sport"]
        main_sport = max(counts, key=counts.get)
        pools = {
            "session_tournament": [card for card in cards
                                   if (card.sport, card.tournament) ==
                                   (session["sport"], session["tournament"])],
            "historical_sport": [card for card in cards if card.sport == main_sport],
            "all_events": list(cards),
        }
        if not all(pools.values()):
            raise ValueError(f"Недостаточно событий для сценария {profile['user_id']}")
        source, = rng.choices(tuple(CHOICE_PROBABILITIES), weights=CHOICE_PROBABILITIES.values())
        choices.append((source, rng.choice(pools[source])))
    return choices


def _simulate_prior_traffic(cards, at):
    rng = random.Random(SEED + 1)
    bets = []
    for card in sorted(cards, key=lambda item: item.event_id):
        for number in range(rng.randrange(7)):
            minutes = rng.randrange(1, 24 * 60)
            bets.append(ConfirmedBet(f"demo-traffic-{card.event_id}-{number}", "demo-background",
                                     card.event_id, at - timedelta(minutes=minutes)))
    return tuple(bets)


def compare_clients(directory, model_report):
    calendar, at, _ = load_public_schedule(directory / "schedule.json")
    events, _ = catalog_snapshot(calendar, at)
    candidates = tuple(card for card in events if card.status == "scheduled" and card.starts_at > at)
    path = directory / "profiles.json"
    profiles = sorted(_read(path)["profiles"], key=lambda item: item["user_id"])
    if not profiles:
        raise ValueError("Требуется хотя бы один профиль")
    choices = _simulate(profiles, candidates)

    report = _read(model_report)
    if at < datetime.fromisoformat(report["periods"]["test_start"]):
        raise ValueError("Снимок расписания предшествует окончанию настройки моделей")
    models = {name: report["models"][name] for name in MODEL_NAMES if name in report["models"]}
    half_life = report["parameters"]["half_life_days"]
    history = load_bet_dataset(path)
    traffic = _simulate_prior_traffic(candidates, at)
    index = BetIndex(history.bets + traffic)
    examples = []
    for profile, (_, target) in zip(profiles, choices):
        user, session = profile["user_id"], profile["session"]
        action = SessionAction(at - timedelta(minutes=1), session["sport"], session["tournament"])
        request = RankingRequest(
            at, user_id=user, device=session["device"], actions=(action,),
            local_utc_offset_minutes=int(at.utcoffset().total_seconds() // 60),
        )
        features = build_features(calendar, request, index, half_life, history_calendar=history.versions)
        examples.append(Example(LabeledQuery(user, request, target.event_id), features))

    scored, _ = score_examples(examples, models)
    return {
        "snapshot_at": at.isoformat(),
        "candidate_count": len(candidates),
        "seed": SEED,
        "choice_probabilities": CHOICE_PROBABILITIES,
        "target_source": "simulated_choice_on_real_fixtures",
        "weights_source": report["source"],
        "simulated_prior_bets_on_candidates": len(traffic),
        "reference_distribution": reference_distribution(examples),
        "model_report": model_report.as_posix(),
        "k": TOP_K,
        "metrics": {name: ranking_metrics(scored, name) for name in models},
        "clients": [
            {"user_id": profile["user_id"], "name": profile["name"], "choice_pool": source,
             "event_id": card.event_id, "match": card.title, "sport": card.sport,
             "positions_at_5": positions}
            for profile, (source, card), (_, positions) in zip(profiles, choices, scored)
        ],
    }


def render_comparison(report):
    clients = report["clients"]
    lines = [
        SECTION, "",
        f"В оценке {len(clients)} вымышленных клиентов, по одному запросу на каждого. "
        f"Все модели ранжируют одни и те же {report['candidate_count']} реальных матчей "
        "из зафиксированного снимка. Целевой матч для каждого клиента выбран симуляцией.", "",
        f"Генератор с фиксированным seed {report['seed']} сначала выбирает группу матчей. "
        "С вероятностью 60% берёт турнир из действия в сессии, с вероятностью 30% — самый "
        "частый вид спорта в истории, с вероятностью 10% — весь список. Внутри группы матч "
        "выбирается равновероятно. Выбор зафиксирован до расчёта выдачи. "
        f"Источник готовых весов — {report['weights_source']}. На этих шести примерах модели не переобучались.",
        "", "### Смоделированные цели", "",
        "| Клиент | Целевой матч | Группа, из которой выбран матч |",
        "| --- | --- | --- |",
    ]
    lines.insert(4, f"Для базовой выдачи независимо смоделировано "
                 f"{report['simulated_prior_bets_on_candidates']} ставок фонового трафика "
                 "на будущие матчи за 24 часа до запроса. Для расчёта предпочтений шести профилей "
                 "используется их собственная история.\n")
    for item in clients:
        choice_label = CHOICE_LABELS[item["choice_pool"]]
        lines.append(f"| {item['name']} | {item['match']} | {choice_label} |")
    lines.extend(["", "### Метрики и позиции целевого матча", "",
                  "Hit Rate@5 — доля попаданий целевого матча в первую пятёрку. "
                  "MRR@5 — средняя обратная позиция, с нулём для промаха. "
                  "Прочерк означает, что матч оказался за пределами топ‑5.", "",
                  "| Модель | Попадания | Hit Rate@5 | MRR@5 | "
                  + " | ".join(item["name"] for item in clients) + " |",
                  "| --- |" + " ---: |" * (3 + len(clients))])
    for name, result in report["metrics"].items():
        positions = [item["positions_at_5"][name] for item in clients]
        hits = sum(position is not None for position in positions)
        joined = " | ".join(str(position) if position else "—" for position in positions)
        lines.append(f"| {MODEL_NAMES[name]} | {hits}/{result['queries']} | "
                     f"{result['hit_rate_at_5']:.2%} | {result['mrr_at_5']:.4f} | {joined} |")
    history = report["metrics"]["history_pairwise"]
    context = report["metrics"]["context_pairwise"]
    hit_delta = (context["hit_rate_at_5"] - history["hit_rate_at_5"]) * 100
    mrr_delta = context["mrr_at_5"] - history["mrr_at_5"]
    lines.extend(["", f"Разница между парными моделями с контекстом и по истории — "
                  f"{hit_delta:+.2f} п. п. по Hit Rate@5 и {mrr_delta:+.4f} по MRR@5. "
                  "Популярность рассчитывается по фоновым ставкам, сделанным до запроса.", "",
                  f"Один случай меняет Hit Rate@5 на {100 / len(clients):.2f} процентного пункта. "
                  "Схема симуляции чаще отдаёт предпочтение контексту. Метрики показывают, как "
                  "модели отработали на заданных сценариях, а качество для клиентов букмекера "
                  "проверяется по реальным подтверждённым ставкам.",
                  "", "[Цели, позиции и метрики в JSON](comparison.json)."])
    return "\n".join(lines) + "\n"


def write_comparison(directory, model_report):
    report = compare_clients(directory, model_report)
    section = render_comparison(report)
    path = directory / "checks.md"
    previous = path.read_text(encoding="utf-8-sig").partition(SECTION)[0].rstrip()
    (directory / "comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    path.write_text(f"{previous}\n\n{section}", encoding="utf-8")
    return section
