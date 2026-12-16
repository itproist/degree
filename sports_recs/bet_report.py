"""Таблицы консольного отчёта проектной ВКР."""


MODEL_NAMES = {
    "popularity": "Популярность",
    "history_rule": "Правило по истории",
    "context_rule": "Правило с контекстом",
    "history_pairwise": "Парная модель по истории",
    "context_pairwise": "Парная модель с контекстом",
    "without_time": "Парная модель без времени",
    "without_device": "Парная модель без устройства",
    "without_actions": "Парная модель без действий",
    "line_or_popularity": "Порядок линии или популярность",
    "history_trees": "Деревья по истории",
    "context_trees": "Деревья с контекстом",
    "trees_without_time": "Деревья без времени",
    "trees_without_device": "Деревья без устройства",
    "trees_without_actions": "Деревья без действий",
    "bayes": "Байесовское сглаживание",
    "two_speed_history": "Двухскоростная модель, история",
    "two_speed_context": "Двухскоростная модель, контекст",
    "history_softmax": "Softmax, история",
    "context_softmax": "Softmax, контекст",
    "history_fm": "Факторизационная машина, история",
    "context_fm": "Факторизационная машина, контекст",
}

COMPARISONS = {
    "context_vs_history": "Парные модели, вклад контекста",
    "context_rule_vs_history_rule": "Правила, вклад контекста",
    "context_vs_without_time": "Парная модель, вклад времени",
    "context_vs_without_device": "Парная модель, вклад устройства",
    "context_vs_without_actions": "Парная модель, вклад действий",
    "history_vs_reference": "Парная модель по истории против базовой выдачи",
    "context_vs_reference": "Парная модель с контекстом против базовой выдачи",
    "trees_context_vs_history": "Деревья, вклад контекста",
    "trees_vs_linear_history": "Деревья против линейной модели по истории",
    "trees_vs_linear_context": "Деревья против линейной модели с контекстом",
    "trees_context_vs_without_time": "Деревья, вклад времени",
    "trees_context_vs_without_device": "Деревья, вклад устройства",
    "trees_context_vs_without_actions": "Деревья, вклад действий",
    "two_speed_context_vs_history": "Двухскоростная модель, вклад сессии",
    "softmax_context_vs_history": "Softmax, вклад контекста",
    "fm_context_vs_history": "Факторизационная машина, вклад контекста",
    "bayes_vs_reference": "Сглаживание против базовой выдачи",
    "two_speed_vs_linear": "Двухскоростная модель против линейной с контекстом",
    "softmax_vs_linear": "Softmax против линейной с контекстом",
    "fm_vs_linear": "Факторизационная машина против линейной с контекстом",
}


def _number(value, spec=".4f"):
    return format(value, spec) if value is not None else "—"


def _points(value):
    return _number(value * 100 if value is not None else None, "+.2f")


def _interval(values, show):
    return f"[{show(values[0])}, {show(values[1])}]" if values else "—"


def score_table(report):
    lines = [
        "| Модель | Запросы | Hit Rate@5 | MRR@5 | Охват событий@5 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for model, row in report["test_metrics"].items():
        lines.append(f"| {MODEL_NAMES[model]} | {row['queries']} | "
                     f"{_number(row['hit_rate_at_5'])} | {_number(row['mrr_at_5'])} | "
                     f"{_number(row['catalog_coverage_at_5'], '.2%')} |")
    return "\n".join(lines)


def _sample_table(counts):
    columns = ("requests", "outside_cohort", "no_bet", "incomplete_window",
               "unavailable_target", "available_target")
    lines = [
        "| Период | Запросы | Вне выборки | Без ставки | Неполное окно | Цель недоступна | Цель доступна |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in (("train", "Обучение"), ("validation", "Настройка"), ("test", "Тест")):
        values = " | ".join(str(counts[key].get(column, 0)) for column in columns)
        lines.append(f"| {label} | {values} |")
    return "\n".join(lines)


def _depth_table(analysis):
    observed = analysis["observed_targets"]
    available = analysis["available_targets"]
    lines = [
        "## Глубина выдачи и доступность цели", "",
        f"Восстановленная линия содержала {available} из {observed} целей теста "
        f"({_number(analysis['target_recall'], '.1%')}). "
        "В сквозной доле попаданий недоступная цель считается промахом.", "",
        "| k | Hit Rate по истории | Hit Rate с контекстом | Сквозная доля по истории | Сквозная доля с контекстом |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in analysis["depths"]:
        hits = (row["history_hits"], row["context_hits"])
        rates = [_number(count / total if total else None, ".1%")
                 for total in (available, observed) for count in hits]
        lines.append(f"| {row['k']} | {' | '.join(rates)} |")
    return lines


def render_report(report):
    periods = report["periods"]
    protocol = report["protocol"]
    parameters = report["parameters"]
    lines = [
        "# Оценка рекомендаций спортивных событий", "",
        f"Источник — {report['source']}.", "",
        f"Обучение с {periods['start']} до {periods['validation_start']}. "
        f"Настройка до {periods['test_start']}. Тест до {periods['end']}. "
        "Правая граница каждого периода исключена.", "",
        f"В тестовую выборку вошло {report['cohort_users']} клиентов с "
        f"{protocol['min_weekly_bets']} и более ставками как минимум на {protocol['min_sports']} "
        "вида спорта за неделю перед тестом. "
        f"Окно атрибуции — до {protocol['window_minutes']} минут.", "",
        "## Подготовка выборки", "", _sample_table(report["query_counts"]), "",
        "## Подбор параметров", "",
        f"На настройке выбраны период полураспада {parameters['half_life_days']} дней "
        f"и коэффициент регуляризации {parameters['l2']}. "
        f"В обучении использовано {report['training_pairs']} пар событий.", "",
        "| Полураспад, дней | L2 | Hit Rate@5 | MRR@5 |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for row in report["validation_grid"]:
        lines.append(f"| {row['half_life_days']} | {row['l2']} | "
                     f"{_number(row['hit_rate_at_5'])} | {_number(row['mrr_at_5'])} |")
    lines.extend(["", "## Метрики на отложенном периоде", "", score_table(report), "",
                  f"Знаменатель охвата — {report['eligible_catalog_events']} уникальных событий "
                  "из доступных наборов оценённых запросов.", "",
                  "## Вклад контекста и групп признаков", "",
                  f"95%-е интервалы рассчитаны парным бутстрэпом по клиентам "
                  f"({protocol['bootstrap_samples']} повторов).", "",
                  "| Сравнение | Клиенты | Δ Hit Rate@5, п. п. | 95% ДИ, п. п. | Δ MRR@5 | 95% ДИ |",
                  "| --- | ---: | ---: | --- | ---: | --- |"])
    for key, row in report["paired_comparisons"].items():
        lines.append(f"| {COMPARISONS[key]} | {row['users']} | "
                     f"{_points(row['hit_rate_difference'])} | "
                     f"{_interval(row['hit_rate_ci95'], _points)} | "
                     f"{_number(row['mrr_difference'], '+.4f')} | "
                     f"{_interval(row['mrr_ci95'], _number)} |")
    if "reference_distribution" in report:
        reference = report["reference_distribution"]
        lines.extend(["", "## Состав базовой выдачи", "",
                      f"Полный записанный порядок линии использован в {reference['recorded_order']} запросах. "
                      f"В {reference['popularity_distinguishes']} запросах число ставок за предшествующие сутки "
                      f"различалось у кандидатов. В {reference['start_time_tiebreak']} запросах оценки "
                      "совпадали и порядок определило время начала, затем ID события."])
    if "session_sensitivity" in report:
        lines.extend(["", "## Чувствительность к весу сессии", "",
                      "Веса заданы до расчёта. Таблица показывает чувствительность на тесте.", "",
                      "| Вес сессии | Запросы | Hit Rate@5 | MRR@5 |", "| ---: | ---: | ---: | ---: |"])
        for row in report["session_sensitivity"]:
            lines.append(f"| {row['session_share']:.2f} | {row['queries']} | "
                         f"{_number(row['hit_rate_at_5'])} | {_number(row['mrr_at_5'])} |")
    if "depth_analysis" in report:
        lines.extend(["", *_depth_table(report["depth_analysis"])])
    if report["slices"]:
        lines.extend(["", "## Срезы теста", "",
                      "| Группа | Запросы | Hit Rate@5 по истории | Hit Rate@5 с контекстом "
                      "| MRR@5 по истории | MRR@5 с контекстом |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for row in report["slices"]:
        labels = {"date_utc": "Дата UTC", "sport": "Вид спорта", "actions": "Действия",
                  "tournament": "Турнир"}
        label = labels[row["dimension"]]
        value = {"yes": "есть", "no": "нет"}.get(row["value"], row["value"])
        value = value.replace("|", r"\|").replace("\n", " ")
        history, context = row["history"], row["context"]
        lines.append(f"| {label} — {value} | {context['queries']} | "
                     f"{_number(history['hit_rate_at_5'])} | {_number(context['hit_rate_at_5'])} | "
                     f"{_number(history['mrr_at_5'])} | {_number(context['mrr_at_5'])} |")
    examples = (("с улучшением", report["example"]), ("с ухудшением", report.get("worse_example")))
    for label, example in examples:
        if example is None:
            continue
        title = example["target"].replace("\n", " ")
        lines.extend(["", f"## Пример запроса {label}", "",
                      f"Целевое событие — {title}. Выбран запрос с наибольшим изменением обратной позиции.",
                      "", "| Модель | Позиция в первой пятёрке |", "| --- | ---: |"])
        for key in ("popularity", "history_rule", "context_rule",
                    "history_pairwise", "context_pairwise"):
            lines.append(f"| {MODEL_NAMES[key]} | {example['target_top_5_positions'][key] or '—'} |")
    if not report["test_metrics"]["history_pairwise"]["queries"]:
        lines.extend(["", "В тесте нет запросов с доступным целевым событием. "
                      "Для оценки нужны наблюдения из целевой выборки."])
    if report["source"].startswith("синтетический"):
        lines.extend(["", "## Интерпретация", "",
                      "Результат характеризует сценарий генератора и проверяет воспроизводимость расчётов. "
                      "Для вывода по клиентам букмекера нужна оценка по их подтверждённым ставкам."])
    return "\n".join(lines) + "\n"
