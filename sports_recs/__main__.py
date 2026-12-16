"""Консольный запуск проектной ВКР."""

import argparse
import json
import sys
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path

from .bet_audit import inspect_requests
from .bet_data import CONTEXT_STRENGTH, load_bet_dataset, synthetic_bet_dataset
from .bet_evaluation import evaluate
from .bet_ranking import RULES, BetIndex, build_features, recommend
from .bet_report import MODEL_NAMES, render_report, score_table
from .bet_study import render_study, synthetic_study, weekly_study
from .client_comparison import write_comparison
from .line_controls import check_line
from .line_replay import render_replay, replay_line
from .public_feed import SNAPSHOT, load_public_schedule
from .ranking import RankingRequest, SessionAction


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Требуется положительное целое число")
    return number


def _input(path):
    data = load_bet_dataset(path)
    if data.simulated_bets:
        return data, "синтетический журнал ставок на реальные матчи"
    source = ("пользовательский Excel-журнал ставок" if path.suffix.lower() == ".xlsx"
              else "предоставленный журнал подтверждённых ставок")
    return data, source


def _write_json(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _evaluate(args):
    fingerprint = sha256(args.input.read_bytes()).hexdigest() if args.input else None
    data, source = (_input(args.input) if args.input else
                    (synthetic_bet_dataset(args.seed, args.scenario), f"синтетический сценарий {args.scenario}"))
    report = evaluate(data, seed=args.seed, bootstrap_samples=args.bootstrap,
                      window_minutes=args.window_minutes, source=source, trees=args.trees,
                      analysis=args.analysis_models)
    if args.input:
        if sha256(args.input.read_bytes()).hexdigest() != fingerprint:
            raise ValueError("Входной файл изменился во время расчёта. Повторите запуск.")
        report["input_sha256"] = fingerprint
    _write_json(args.output / "report.json", report)
    (args.output / "report.md").write_text(render_report(report), encoding="utf-8")
    print(f"Источник — {source}.\n")
    print(score_table(report))
    print(f"\nОтчёты сохранены в {args.output}")


def _study(args):
    options = dict(weeks=args.weeks, seed=args.seed, bootstrap_samples=args.bootstrap,
                   window_minutes=args.window_minutes, analysis=args.analysis_models)
    if args.input:
        data, source = _input(args.input)
        report = {"scenarios": {source: weekly_study(data, source=source, **options)}}
    else:
        report = synthetic_study(**options)
    _write_json(args.output / "report.json", report)
    (args.output / "report.md").write_text(render_study(report), encoding="utf-8")
    print(f"Отчёты по отложенным неделям сохранены в {args.output}")


def _audit(args):
    data, source = _input(args.input)
    report = inspect_requests(data, args.request_id, window_minutes=args.window_minutes,
                              half_life=args.half_life_days)
    _write_json(args.output, {"source": source, **report})
    for row in report["requests"]:
        print(f"{row['request_id']} — кандидатов {len(row['candidates'])}, "
              f"цель {row['target_event_id'] or '—'}")


def _line_replay(args):
    data, _ = _input(args.input)
    with args.model_report.open(encoding="utf-8-sig") as file:
        fit = json.load(file)
    if fit.get("input_sha256") != sha256(args.input.read_bytes()).hexdigest():
        raise ValueError("Отчёт моделей должен быть рассчитан на исходном входном файле.")
    versions = load_bet_dataset(args.scenario_workbook).versions if args.scenario_workbook else None
    report = replay_line(data, fit, args.request_id, versions=versions)
    _write_json(args.output / "report.json", report)
    (args.output / "report.md").write_text(render_replay(report), encoding="utf-8")
    print(f"Проверено состояний линии: {len(report['steps'])}. Отчёты сохранены в {args.output}")


def _check_line(args):
    data, _ = _input(args.input)
    versions = load_bet_dataset(args.scenario_workbook).versions if args.scenario_workbook else None
    report = check_line(data, args.request_id, copied_versions=versions)
    _write_json(args.output, report)
    if not all(item["passed"] for item in report["checks"]):
        raise ValueError("Одна из проверок линии не пройдена. Подробности сохранены в отчёте.")
    print(f"Проверки линии сохранены в {args.output}")


def _recommend(args):
    calendar, snapshot_at, metadata = load_public_schedule(args.schedule)
    at = args.at or snapshot_at
    offset = at.utcoffset()
    if offset is None:
        raise ValueError("Для времени запроса требуется смещение UTC")
    history = load_bet_dataset(args.input) if args.input else None
    models, half_life = RULES.copy(), 30
    if args.model_report:
        with args.model_report.open(encoding="utf-8-sig") as file:
            report = json.load(file)
        if at < datetime.fromisoformat(report["periods"]["test_start"]):
            raise ValueError("Снимок предшествует окончанию настройки загруженных моделей")
        half_life = report["parameters"]["half_life_days"]
        if half_life <= 0:
            raise ValueError("Период полураспада модели должен быть положительным")
        for name in ("history_pairwise", "context_pairwise"):
            models[name] = report["models"][name]
        for name in ("history_trees", "context_trees"):
            if name in report["models"]:
                models[name] = report["models"][name]
        print(f"Источник весов — {report['source']}.")
    actions = (SessionAction(at - timedelta(minutes=1), args.sport, args.tournament),) if args.sport else ()
    request = RankingRequest(at, user_id=args.user, device=args.device, actions=actions,
                             local_utc_offset_minutes=int(offset.total_seconds() // 60))
    candidates = build_features(calendar, request, BetIndex(history.bets if history else ()),
                                half_life, history_calendar=history.versions if history else ())
    calendar_label = "архивный снимок" if metadata.get("archived") else "снимок расписания"
    print(f"Календарь — {calendar_label} от {snapshot_at.isoformat()}.")
    print(f"Момент запроса — {at.isoformat()}. Кандидатов — {len(candidates)}.")
    if args.sport:
        print(f"Действие в сессии — {args.sport}" + (f", {args.tournament}" if args.tournament else ""))
    if not candidates:
        return
    for name, items in recommend(candidates, models).items():
        print(f"\n{MODEL_NAMES[name]}")
        for item in items:
            print(f"{item.position}. {item.card.title} — {item.card.tournament} · {item.score:.3f}")


def _compare_clients(args):
    print(write_comparison(args.directory, args.model_report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    experiment = commands.add_parser("evaluate", help="Обучить и сравнить модели")
    source = experiment.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="Журнал ставок, запросов и версий линии (JSON или XLSX)")
    source.add_argument("--scenario", choices=tuple(CONTEXT_STRENGTH), help="Синтетический сценарий")
    experiment.add_argument("--output", type=Path, required=True, help="Каталог для отчётов")
    experiment.add_argument("--seed", type=int, default=42)
    experiment.add_argument("--bootstrap", type=_positive, default=1000)
    experiment.add_argument("--window-minutes", type=_positive, default=30)
    experiment.add_argument("--trees", action="store_true", help="Добавить градиентный бустинг по деревьям")
    experiment.add_argument("--analysis-models", action="store_true",
                            help="Добавить сглаживание, модель двух скоростей, Softmax и факторизацию")
    experiment.set_defaults(run=_evaluate, scenario="context")

    study = commands.add_parser("study", help="Сравнить модели на последовательных отложенных неделях")
    study.add_argument("--input", type=Path, help="Без входного журнала используются три сценария симуляции")
    study.add_argument("--output", type=Path, required=True)
    study.add_argument("--weeks", type=_positive, default=3)
    study.add_argument("--seed", type=int, default=42)
    study.add_argument("--bootstrap", type=_positive, default=1000)
    study.add_argument("--window-minutes", type=_positive, default=30)
    study.add_argument("--analysis-models", action="store_true", help="Проверить также четыре аналитические модели")
    study.set_defaults(run=_study)

    audit = commands.add_parser("inspect-requests", help="Проверить кандидатов, признаки и цель по ID запроса")
    audit.add_argument("--input", type=Path, required=True)
    audit.add_argument("--request-id", action="append", required=True)
    audit.add_argument("--output", type=Path, required=True)
    audit.add_argument("--window-minutes", type=_positive, default=30)
    audit.add_argument("--half-life-days", type=_positive, default=30)
    audit.set_defaults(run=_audit)

    replay = commands.add_parser("replay-line", help="Сравнить выдачу при переносе, снятии и возврате событий")
    replay.add_argument("--input", type=Path, required=True)
    replay.add_argument("--model-report", type=Path, required=True)
    replay.add_argument("--request-id", required=True)
    replay.add_argument("--output", type=Path, required=True)
    replay.add_argument("--scenario-workbook", type=Path, help="Копия Excel с контрольными версиями линии")
    replay.set_defaults(run=_line_replay)

    checks = commands.add_parser("check-line", help="Проверить старт матча, задержку обновления и доступ клиентов")
    checks.add_argument("--input", type=Path, required=True)
    checks.add_argument("--request-id", required=True)
    checks.add_argument("--scenario-workbook", type=Path)
    checks.add_argument("--output", type=Path, required=True)
    checks.set_defaults(run=_check_line)

    ranking = commands.add_parser("recommend", help="Показать топ-5 событий в консоли")
    ranking.add_argument("--schedule", type=Path, default=SNAPSHOT)
    ranking.add_argument("--at", type=datetime.fromisoformat)
    ranking.add_argument("--sport", help="Вид спорта как действие текущей сессии")
    ranking.add_argument("--tournament", help="Турнир для этого действия")
    ranking.add_argument("--device", choices=("mobile", "desktop", "tablet"))
    ranking.add_argument("--input", type=Path, help="Журнал для расчёта истории и популярности")
    ranking.add_argument("--user", help="Обезличенный идентификатор клиента из журнала")
    ranking.add_argument("--model-report", type=Path, help="JSON-отчёт с обученными весами")
    ranking.set_defaults(run=_recommend)

    clients = commands.add_parser("compare-clients", help="Сравнить модели на смоделированных выборах")
    clients.add_argument("--directory", type=Path, default=Path("outputs/client-demo"))
    clients.add_argument("--model-report", type=Path, default=Path("outputs/project-vkr/report.json"))
    clients.set_defaults(run=_compare_clients)
    args = parser.parse_args()
    if args.command == "recommend":
        if args.tournament and not args.sport:
            parser.error("--tournament требует --sport")
        if args.user and not args.input:
            parser.error("--user требует --input")
    try:
        args.run(args)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    main()
