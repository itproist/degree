"""Проверка моделей на последовательных отложенных неделях."""

from dataclasses import replace
from datetime import timedelta

from .bet_data import CONTEXT_STRENGTH, synthetic_bet_dataset
from .bet_evaluation import evaluate
from .bet_report import COMPARISONS, MODEL_NAMES, _interval, _number, _points


def weekly_study(data, *, weeks, seed, bootstrap_samples, window_minutes, source, analysis=False):
    week = timedelta(days=7)
    if data.test_start + weeks * week > data.end:
        raise ValueError(f"После начала теста требуется {weeks} полных отложенных недель")
    if data.test_start - week <= data.start:
        raise ValueError("До первой недели теста требуются периоды обучения и настройки")
    results = []
    for number in range(weeks):
        test_start = data.test_start + number * week
        end = test_start + week
        fold = replace(data, validation_start=test_start - week, test_start=test_start, end=end,
                       requests=tuple(query for query in data.requests if query.ranking.at < end))
        try:
            results.append(evaluate(fold, seed=seed, bootstrap_samples=bootstrap_samples,
                                    window_minutes=window_minutes, source=source, trees=True, analysis=analysis))
        except ValueError as error:
            raise ValueError(f"Неделя {test_start.date()} — {error}") from error
    return results


def synthetic_study(*, weeks, seed, bootstrap_samples, window_minutes, analysis=False):
    return {
        "context_strength": CONTEXT_STRENGTH,
        "scenarios": {scenario: weekly_study(
            synthetic_bet_dataset(seed, scenario, test_weeks=weeks),
            weeks=weeks, seed=seed, bootstrap_samples=bootstrap_samples, window_minutes=window_minutes,
            source=f"синтетический сценарий {scenario}", analysis=analysis,
        ) for scenario in CONTEXT_STRENGTH},
    }


def render_study(study):
    lines = [
        "# Устойчивость рекомендаций по отложенным неделям", "",
        "Каждая неделя оценивается один раз. Обучение использует всю предшествующую историю до "
        "семидневной валидации. Модели сравниваются на одних и тех же целевых событиях и кандидатах. "
        "Интервалы рассчитаны парным бутстрэпом по клиентам внутри недели.", "",
    ]
    strengths = study.get("context_strength", {})
    if strengths:
        lines.extend(["Выбор, ставки, линия и сессии смоделированы. "
                      "Коэффициент 0 убирает влияние сессии из генератора, "
                      "0,25 задаёт слабое, 1 задаёт сильное влияние. "
                      "Данные показывают чувствительность метода к условиям симуляции.", ""])
    for scenario, reports in study["scenarios"].items():
        lines.extend([f"## {scenario}", ""])
        for report in reports:
            start = report["periods"]["test_start"][:10]
            stop = report["periods"]["end"][:10]
            counts = report["query_counts"]["test"]
            lines.extend([f"### {start} — {stop}", "",
                          f"Отобрано клиентов: {report['cohort_users']}. "
                          f"Оценено запросов: {counts['available_target']} из {counts['requests']}.", "",
                          "| Модель | Hit Rate@5 | MRR@5 |", "| --- | ---: | ---: |"])
            for name, row in report["test_metrics"].items():
                lines.append(f"| {MODEL_NAMES[name]} | {_number(row['hit_rate_at_5'], '.1%')} "
                             f"| {_number(row['mrr_at_5'])} |")
            lines.extend(["", "| Сравнение | Δ Hit Rate@5, п. п. | 95% ДИ | Δ MRR@5 | 95% ДИ |",
                          "| --- | ---: | --- | ---: | --- |"])
            for name, row in report["paired_comparisons"].items():
                lines.append(f"| {COMPARISONS[name]} | {_points(row['hit_rate_difference'])} "
                             f"| {_interval(row['hit_rate_ci95'], _points)} "
                             f"| {_number(row['mrr_difference'], '+.4f')} "
                             f"| {_interval(row['mrr_ci95'], _number)} |")
            lines.append("")
            lines.extend(["| Срез | Запросы | Δ Hit Rate@5 линейной модели, п. п. "
                          "| Δ Hit Rate@5 деревьев, п. п. |",
                          "| --- | ---: | ---: | ---: |"])
            for linear, trees in zip(report["slices"], report["tree_slices"], strict=True):
                if linear["dimension"] not in {"sport", "actions"}:
                    continue
                label = linear["value"].replace("|", r"\|").replace("\n", " ")
                if linear["dimension"] == "actions":
                    label = "С действием" if label == "yes" else "Без действия"
                deltas = [_points(row["context"]["hit_rate_at_5"] - row["history"]["hit_rate_at_5"])
                          for row in (linear, trees)]
                lines.append(f"| {label} | {linear['context']['queries']} | {' | '.join(deltas)} |")
            lines.append("")
            for family, improved, worsened, names in (
                ("Линейная модель", report["example"], report["worse_example"],
                 ("history_pairwise", "context_pairwise")),
                ("Деревья", report["tree_examples"]["improved"], report["tree_examples"]["worsened"],
                 ("history_trees", "context_trees")),
            ):
                for label, example in (("улучшение", improved), ("ухудшение", worsened)):
                    if example is None:
                        continue
                    positions = example["target_top_5_positions"]
                    history, context = (positions[name] or "вне топ‑5" for name in names)
                    lines.append(f"- {family}, {label}. Запрос {example['request']}, "
                                 f"позиция по истории {history}, с контекстом {context}.")
            lines.append("")
    return "\n".join(lines)
