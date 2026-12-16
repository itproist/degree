"""Таблицы по повторным прогонам для экспериментальной главы ВКР."""

import argparse
import json
from pathlib import Path
from statistics import mean

from .bet_report import MODEL_NAMES


EXCEL_MODELS = (
    "line_or_popularity", "context_rule", "history_pairwise", "context_pairwise",
    "context_trees", "bayes", "two_speed_history", "two_speed_context", "context_softmax", "context_fm",
)
CONTRASTS = {
    "context_vs_history": "Линейная модель",
    "trees_context_vs_history": "Бустинг",
    "two_speed_context_vs_history": "Двухскоростная модель",
    "softmax_context_vs_history": "Softmax",
    "fm_context_vs_history": "Факторизационная машина",
}
SCENARIOS = {"no-context": "Без контекста", "weak-context": "Слабый контекст", "context": "Сильный контекст"}


def _read(path):
    with path.open(encoding="utf-8-sig") as file:
        return json.load(file)


def _seed_runs(directory, prefix):
    reports = {int(path.parent.name.removeprefix(prefix + "-")): _read(path)
               for path in directory.glob(f"{prefix}-*/report.json")}
    if len(reports) < 2:
        raise ValueError(f"Для {prefix} нужны отчёты минимум двух разных seed")
    return dict(sorted(reports.items()))


def _summary(values):
    return {"mean": mean(values), "min": min(values), "max": max(values)}


def build_tables(directory, controls):
    if not all(check["passed"] for check in controls["checks"]):
        raise ValueError("Для итоговых таблиц нужны пройденные проверки линии")
    excel = _seed_runs(directory, "excel")
    weekly = _seed_runs(directory, "weekly")
    first = next(iter(excel.values()))
    for seed, report in excel.items():
        if (report["seed"] != seed or report["input_sha256"] != first["input_sha256"]
                or report["periods"] != first["periods"] or report["query_counts"] != first["query_counts"]
                or report["protocol"] != first["protocol"]):
            raise ValueError(f"Seed {seed}. Для Excel должны совпадать книга, протокол и выборка")
    excel_rows = []
    for key in EXCEL_MODELS:
        results = [report["test_metrics"][key] for report in excel.values()]
        excel_rows.append({"model": MODEL_NAMES[key],
                           "hit": _summary([row["hit_rate_at_5"] for row in results]),
                           "mrr": _summary([row["mrr_at_5"] for row in results])})
    excel_pairs = []
    for key, name in CONTRASTS.items():
        results = [report["paired_comparisons"][key] for report in excel.values()]
        excel_pairs.append({
            "model": name, "hit": _summary([row["hit_rate_difference"] for row in results]),
            "mrr": _summary([row["mrr_difference"] for row in results]),
            "seed_changes": {seed: report["paired_comparisons"][key]["hit_rate_difference"]
                             for seed, report in excel.items()},
        })

    weekly_detail, weekly_rows = [], []
    reference = next(iter(weekly.values()))
    for key, label in SCENARIOS.items():
        reference_rows = reference["scenarios"][key]
        reference_periods = [row["periods"] for row in reference_rows]
        if not reference_periods:
            raise ValueError(f"Нет недельных наблюдений в сценарии {key}")
        for seed, study in weekly.items():
            rows = study["scenarios"][key]
            if ([row["periods"] for row in rows] != reference_periods
                    or any(row["seed"] != seed or row["protocol"] != reference_rows[i]["protocol"]
                           for i, row in enumerate(rows))):
                raise ValueError(f"Seed {seed}. Недельные периоды или параметры расходятся для {key}")
            for number, row in enumerate(rows, 1):
                for comparison, model in CONTRASTS.items():
                    pair = row["paired_comparisons"][comparison]
                    weekly_detail.append({
                        "scenario": label, "seed": seed, "week": number, "model": model,
                        "queries": pair["queries"], "hit_delta": pair["hit_rate_difference"],
                        "mrr_delta": pair["mrr_difference"], "hit_ci95": pair["hit_rate_ci95"],
                    })
        for model in CONTRASTS.values():
            paired = [row for row in weekly_detail if row["scenario"] == label and row["model"] == model]
            weekly_rows.append({
                "scenario": label, "model": model, "runs": len(paired),
                "hit": _summary([row["hit_delta"] for row in paired]),
                "mrr": _summary([row["mrr_delta"] for row in paired]),
                "positive_hits": sum(row["hit_delta"] > 0 for row in paired),
                "ci_above_zero": sum(bool(row["hit_ci95"] and row["hit_ci95"][0] > 0) for row in paired),
            })
    return {
        "excel_seeds": list(excel), "excel_queries": first["query_counts"]["test"]["available_target"],
        "excel_profiles": first["cohort_users"], "excel_input_sha256": first["input_sha256"],
        "excel_models": excel_rows, "excel_pairs": excel_pairs,
        "excel_detail": [{
            "seed": seed, "model": MODEL_NAMES[key], "hit_rate_at_5": row["hit_rate_at_5"],
            "mrr_at_5": row["mrr_at_5"],
        } for seed, report in excel.items() for key, row in report["test_metrics"].items()],
        "weekly_seeds": list(weekly), "weekly_runs": len({(row["scenario"], row["seed"], row["week"])
                                                        for row in weekly_detail}),
        "weekly_summary": weekly_rows, "weekly_detail": weekly_detail, "line_checks": controls["checks"],
    }


def _number(value, spec, factor=1):
    return format(factor * value, spec).replace(".", ",")


def _range(row, spec, factor=1):
    return f"{_number(row['min'], spec, factor)}…{_number(row['max'], spec, factor)}"


def render_tables(data):
    seeds = ", ".join(map(str, data["excel_seeds"]))
    weekly = ", ".join(map(str, data["weekly_seeds"]))
    start, delay, access = data["line_checks"]
    during, received = delay["points"][1:3]
    replacement = ", ".join(received["new_in_top"])
    original, blocked, control = access["points"]
    lines = [
        "# Приложение А. Повторные прогоны и контрольные сценарии", "",
        "### Таблица А.1. Проверка актуальности и доступности линии", "",
        "| Сценарий | Критерий | Результат |",
        "| --- | --- | --- |",
        f"| Начало матча | Событие входит в кандидаты за секунду до старта и исключается при наступлении старта | "
        f"Позиция до старта — {start['points'][0]['rank']}. В секунду старта и через секунду события в выдаче нет. "
        "В сохранённой версии стоял предматчевый статус. |",
        f"| Запоздавшее обновление | Снятие вступает в силу в выдаче с получением версии | "
        f"Задержка получения — {delay['timeline']['feed_delay_seconds']} с. На предыдущей секунде матч ещё "
        f"на месте {during['rank']}. В момент получения он исключён. В топ‑5 вошёл {replacement}. |",
        f"| Доступность для клиентов | При одном снимке ограничение влияет на выбранного клиента | "
        f"{blocked['user_id']} увидел {blocked['candidate_count']} кандидатов, "
        f"{control['user_id']} — {control['candidate_count']}. Для исходного клиента без ограничения было "
        f"{original['candidate_count']} кандидатов. |", "",
        "Изменение у источника, задержка передачи и ограничение клиента заданы в контрольных сценариях. "
        "Во втором сценарии до получения версии снимок расходится с модельным состоянием у источника.", "",
        "### Таблица А.2. Метрики моделей на фиксированном журнале Excel", "",
        f"Seed — {seeds}. В каждом прогоне те же {data['excel_queries']} тестовых запросов и "
        f"{data['excel_profiles']} профиля. Повторы показывают чувствительность к случайности обучения "
        "на одной выборке.", "",
        "| Модель | Средний Hit Rate@5, % | Мин.–макс., % | Средний MRR@5 | Мин.–макс. MRR@5 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in data["excel_models"]:
        hit, mrr = row["hit"], row["mrr"]
        lines.append(f"| {row['model']} | {_number(hit['mean'], '.2f', 100)} | {_range(hit, '.2f', 100)} | "
                     f"{_number(mrr['mean'], '.4f')} | {_range(mrr, '.4f')} |")
    lines.extend(["", "### Таблица А.3. Вклад контекста на Excel при каждом seed", "",
                  "| Модель | " + " | ".join(f"Seed {seed}" for seed in data["excel_seeds"])
                  + " | Средняя Δ Hit Rate@5 | Средняя Δ MRR@5 |",
                  "| --- | " + " | ".join(["---:"] * (len(data["excel_seeds"]) + 2)) + " |"])
    for row in data["excel_pairs"]:
        values = " | ".join(_number(value, "+.2f", 100) for value in row["seed_changes"].values())
        lines.append(f"| {row['model']} | {values} | {_number(row['hit']['mean'], '+.2f', 100)} | "
                     f"{_number(row['mrr']['mean'], '+.4f')} |")
    lines.extend([
        "", "В таблице показана разница «контекст − история» внутри одного семейства моделей. "
        "Разности Hit Rate@5 указаны в процентных пунктах.", "",
        "### Таблица А.4. Вклад контекста в недельных сценариях", "",
        f"Seed — {weekly}. Каждое зерно задаёт новый смоделированный журнал. Для каждого сценария "
        "использованы три неперекрывающиеся тестовые недели. Среднее рассчитано с равным весом прогонов. "
        "Столбец с интервалами считает прогоны, в которых нижняя граница 95%-го бутстрэп-интервала по "
        "клиентам выше нуля.", "",
        "| Сценарий | Модель | Средняя Δ Hit Rate@5, п. п. | Мин.–макс., п. п. | Средняя Δ MRR@5 | "
        "Положительных Δ | 95% ДИ выше нуля |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in data["weekly_summary"]:
        lines.append(f"| {row['scenario']} | {row['model']} | {_number(row['hit']['mean'], '+.2f', 100)} | "
                     f"{_range(row['hit'], '+.2f', 100)} | {_number(row['mrr']['mean'], '+.4f')} | "
                     f"{row['positive_hits']}/{row['runs']} | {row['ci_above_zero']}/{row['runs']} |")
    lines.extend(["", "Выводы по таблице относятся к симуляции. Число положительных прогонов описывает "
                  "устойчивость эффекта в заданных сценариях. Интервалы в исходных отчётах относятся к "
                  "клиентам отдельной недели.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--line-checks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        data = build_tables(args.runs, _read(args.line_checks))
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "tables.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
                                                 + "\n", encoding="utf-8")
        (args.output / "Таблицы экспериментальной главы.md").write_text(render_tables(data), encoding="utf-8")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
