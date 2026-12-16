"""Локальная браузерная демонстрация выдачи спортивных событий."""

import argparse
import json
import sys
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta
from functools import partial
from html import escape
from math import isfinite
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

from .ranking import (
    BASE_FEATURE_NAMES, CONTEXT_FEATURE_NAMES, DEVICE_SPORT_PREFIX, SAMPLE_AT, TIME_SPORT_PREFIX,
    Opening, RankingRequest, SessionAction, catalog_snapshot, load_catalog, rank, sample_catalog,
)


_SESSIONS = {"none": "Без действий", "football": "Футбол", "hockey": "Хоккей"}
_STATUSES = {"scheduled": "До начала", "live": "В эфире"}


def _load_model(path):
    with path.open(encoding="utf-8-sig") as file:
        report = json.load(file)
    try:
        weights = report["training"]["weights"]
        base, context = weights["base"], weights["context"]
    except (TypeError, KeyError) as error:
        raise ValueError("В отчёте нужны веса обученных моделей base и context") from error

    for name, model, features, prefixes in (
        ("base", base, BASE_FEATURE_NAMES, ()),
        ("context", context, CONTEXT_FEATURE_NAMES, (TIME_SPORT_PREFIX, DEVICE_SPORT_PREFIX)),
    ):
        if not isinstance(model, dict) or not model:
            raise ValueError(f"Модель {name} должна содержать веса признаков")
        for feature, weight in model.items():
            if feature not in features and not feature.startswith(prefixes):
                raise ValueError(f"Неизвестный признак модели {name}: {feature}")
            if type(weight) not in (int, float) or not isfinite(weight):
                raise ValueError(f"Вес признака {name}.{feature} должен быть конечным числом")
    return {"base_weights": base, "context_weights": context}


def _ranking_section(ranking, title, items, model_version, local_zone, event_url, *,
                     previous=None, can_finish=False):
    rows = []
    for item in items:
        card = item.card
        delta_text = ""
        finish_button = ""
        if can_finish:
            finish_button = (
                f'<button class="finish" form="finish-event" name="finish" '
                f'value="{escape(card.event_id)}" '
                f'aria-label="Завершить событие «{escape(card.title)}»">Завершить</button>'
            )
        if previous is not None:
            position = previous.get(card.event_id)
            if position is None:
                delta_text = '<span class="delta moved">Вошло в топ‑10</span>'
            else:
                change = position - item.position
                label = f"{change:+d}" if change else "0"
                style = "moved" if change else ""
                delta_text = f'<span class="delta {style}">Сдвиг {label}</span>'
        starts = card.starts_at.astimezone(local_zone).strftime("%d.%m, %H:%M")
        rows.append(f"""
          <li data-event="{escape(card.event_id)}">
            <span class="position" aria-label="Позиция {item.position}">{item.position}</span>
            <div class="event">
              <small>{escape(card.sport)} · {escape(card.tournament)}</small>
              <h3><a href="{event_url(card.event_id)}">{escape(card.title)}</a></h3>
              <p>{_STATUSES[card.status]} · {starts}</p>
            </div>
            <div class="metrics">
              <span>Оценка <strong>{item.score:.3f}</strong></span>{delta_text}{finish_button}
            </div>
          </li>""")
    listing = f"<ol>{''.join(rows)}</ol>" if rows else '<p class="empty">Нет событий для показа.</p>'
    return f"""
      <section id="{ranking}" aria-labelledby="{ranking}-title">
        <header><h2 id="{ranking}-title">{title}</h2><code>{escape(model_version)}</code></header>
        {listing}
      </section>"""


def _page(calendar, at, session, completed, eligible, model, path, filters, opened, current, device):
    actions = []
    if session != "none":
        actions.append(SessionAction(at - timedelta(minutes=2), sport=_SESSIONS[session]))
    for index, event_id in enumerate(opened):
        card = eligible[event_id]
        action_at = at - timedelta(seconds=1, microseconds=len(opened) - index)
        actions.append(SessionAction(action_at, card.sport, card.tournament))
    openings = [Opening(event_id, at - timedelta(minutes=1)) for event_id in opened]
    completed_cards = [eligible[event_id] for event_id in sorted(completed)]
    if completed_cards:
        calendar = tuple(card for card in calendar if card.received_at <= at)
        at += timedelta(seconds=1)
        calendar += tuple(replace(card, received_at=at, status="finished")
                          for card in completed_cards)
    if current:
        filters = {"event": current.event_id}

    def matching(card):
        if current:
            related = (card.sport == current.sport
                       or bool(set(card.participants) & set(current.participants)))
            return card.event_id != current.event_id and related
        return (all(getattr(card, key) == value for key, value in filters.items())
                and (path != "/live" or card.status == "live"))

    snapshot, excluded = catalog_snapshot(calendar, at)
    if path == "/" and not filters:
        scoped_calendar = calendar
    else:
        known = (*snapshot, *(item.card for item in excluded))
        wanted = {card.event_id for card in known if matching(card)}
        scoped_calendar = tuple(card for card in calendar if card.event_id in wanted)
    request = RankingRequest(at, device=device, actions=actions,
                             local_utc_offset_minutes=int(at.utcoffset().total_seconds() // 60))
    try:
        result = rank(scoped_calendar, request, openings, **(model or {}))
    except ArithmeticError:
        if not model:
            raise
        model = None
        result = rank(scoped_calendar, request, openings)
    fallback = model is None
    input_cards = (*[item.card for item in result.candidates],
                   *[item.card for item in result.excluded])
    reasons = Counter(item.reason for item in result.excluded)
    reason_labels = {
        "season_outcome": "Итоги сезона", "unsupported_kind": "Другой тип записи",
        "unavailable": "Недоступно", "ineligible_status": "Статус исключает показ",
    }
    explanation = ", ".join(f"{reason_labels[reason]} — {count}"
                            for reason, count in sorted(reasons.items()))
    device_label = {"desktop": "Компьютер", "mobile": "Смартфон"}.get(device, "Устройство неизвестно")
    state_fields = [("session", session), *(("opened", event) for event in opened),
                    *(("finished", event) for event in sorted(completed))]

    def url(destination, **params):
        return escape(destination + "?" + urlencode([*state_fields, *params.items()]))

    def event_url(event):
        return url("/event", event=event)
    popularity = _ranking_section(
        "popularity", "По популярности", result.popularity, result.model_versions["popularity"],
        at.tzinfo, event_url, can_finish=fallback,
    )
    base = _ranking_section(
        "base", "Базовая модель", result.base, result.model_versions["base"], at.tzinfo, event_url,
    ) if model else ""
    layout = "rankings"
    context = ""
    if fallback:
        layout += " fallback"
        method = "Обученная модель недоступна. Показана выдача по популярности."
    else:
        comparison = result.base if model else result.popularity
        context = _ranking_section(
            "context", "Связанные события" if current else "С учётом контекста",
            result.context, result.model_versions["context"], at.tzinfo, event_url,
            previous={item.card.event_id: item.position for item in comparison}, can_finish=True,
        )
        if model:
            layout += " trained"
            method = ("Базовая и контекстная модели используют веса из отчёта. "
                      "Сдвиг показывает изменение позиции относительно базовой модели.")
        else:
            method = ("Контекстное правило работает без обученных весов. "
                      "Сдвиг показывает изменение позиции относительно выдачи по популярности.")
    options = "".join(
        f'<button name="session" value="{key}" aria-pressed="{str(key == session).lower()}">'
        f'{label}</button>' for key, label in _SESSIONS.items()
    )
    def hidden(fields):
        return "".join(f'<input type="hidden" name="{key}" value="{escape(value)}">'
                       for key, value in fields)

    state = hidden([*state_fields[1:], *filters.items()])
    sports = sorted({card.sport for card in eligible.values()})
    tournaments = sorted({(card.sport, card.tournament) for card in eligible.values()})
    sport_links = " ".join(f'<a href="{url("/sport", sport=sport)}">{escape(sport)}</a>'
                           for sport in sports)
    tournament_links = " ".join(
        f'<a href="{url("/tournament", sport=sport, tournament=tournament)}">'
        f'{escape(tournament)} <small>({escape(sport)})</small></a>'
        for sport, tournament in tournaments
        if path != "/sport" or filters.get("sport") == sport
    )
    title = {"/": "Рекомендации спортивных событий", "/live": "Live",
             "/sport": filters.get("sport", "Виды спорта"),
             "/tournament": filters.get("tournament", "Турниры"),
             "/event": current.title if current else ""}[path]
    detail = (f"<p>{escape(current.sport)} · {escape(current.tournament)} · "
              f"{_STATUSES[current.status]}</p>"
              f"<p>{escape(', '.join(current.participants))}</p>") if current else ""
    finished_notes = "".join(
        f"<li>{escape(card.title)} · Завершено</li>" for card in completed_cards
    )
    finished_list = f"<ul>{finished_notes}</ul>" if finished_notes else ""
    timestamp = at.isoformat(sep=" ", timespec="seconds")
    comparison_ranking = result.popularity if fallback else result.context
    return f"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Рекомендации спортивных событий</title>
  <link rel="stylesheet" href="/demo.css">
</head>
<body>
  <main>
    <header class="intro">
      <h1>{escape(title)}</h1>
      {detail}
    </header>
    <div class="controls">
      <nav aria-label="Разделы каталога">
        <a href="{url('/')}">Главная</a> <a href="{url('/live')}">Live</a>
        <details><summary>Виды спорта</summary>{sport_links}</details>
        <details><summary>Турниры</summary>{tournament_links}</details>
      </nav>
      <form method="get" action="{path}">
        {state}
        <fieldset><legend>Контекст сессии</legend>{options}</fieldset>
      </form>
      <form method="get" action="{path}" id="finish-event">
        {state}<input type="hidden" name="session" value="{session}">
      </form>
      <a class="reset" href="/">Сбросить демонстрацию</a>
      <p>Контекст «{escape(actions[-1].sport if actions else _SESSIONS[session])}» · {device_label}</p>
    </div>
    <section id="calendar" aria-labelledby="calendar-title">
      <h2 id="calendar-title">Снимок календаря</h2>
      <p><time datetime="{at.isoformat()}">{timestamp}</time> · Допущено {len(result.candidates)}
        из {len(result.candidates) + len(result.excluded)} карточек</p>
      <p>Турниров на входе {len({(card.sport, card.tournament) for card in input_cards})},
        среди кандидатов {len({(item.card.sport, item.card.tournament) for item in result.candidates})},
        в {'выдаче по популярности' if fallback else 'контекстной выдаче'}
        {len({(item.card.sport, item.card.tournament) for item in comparison_ranking})}</p>
      {f"<p>Исключения. {explanation}</p>" if explanation else ""}
      {finished_list}
    </section>
    <div class="{layout}">{popularity}{base}{context}</div>
    <p class="method">{'Популярность учитывает открытия за предыдущие 24 часа.' if opened else 'Открытий за 24 часа нет. Выдача по популярности следует расписанию.'}
      {method}</p>
  </main>
</body>
</html>"""


class _Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, calendar, at, eligible, model, **kwargs):
        self.calendar = calendar
        self.at = at
        self.eligible = eligible
        self.model = model
        super().__init__(*args, **kwargs)

    def do_GET(self):
        target = urlsplit(self.path)
        if target.path == "/demo.css":
            content = Path(__file__).with_name("demo.css").read_bytes()
            content_type = "text/css; charset=utf-8"
        elif target.path in {"/", "/sport", "/tournament", "/live", "/event"}:
            params = parse_qs(target.query)
            session = params.get("session", ["none"])[0]
            completed = set(params.get("finished", []) + params.get("finish", []))
            opened = list(dict.fromkeys(params.get("opened", [])))
            if session not in _SESSIONS or not completed.union(opened).issubset(self.eligible):
                self.send_error(400)
                return
            current = None
            if target.path == "/event":
                event_id = params.get("event", [""])[0]
                current = self.eligible.get(event_id)
                if current is None or event_id in completed:
                    self.send_error(404)
                    return
                opened = [event for event in opened if event != event_id] + [event_id]
            filters = {name: params[name][0] for name in ("sport", "tournament") if name in params}
            agent = self.headers.get("User-Agent", "").lower()
            device = None
            if "mozilla" in agent:
                device = "mobile" if "mobile" in agent or "android" in agent else "desktop"
            content = _page(
                self.calendar, self.at, session, completed, self.eligible, self.model,
                target.path, filters, opened, current, device,
            ).encode("utf-8")
            content_type = "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, format, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000, help="Локальный порт (0 для автовыбора)")
    parser.add_argument("--model", type=Path, help="Путь к отчёту эксперимента с весами моделей")
    parser.add_argument("--catalog", type=Path, help="Путь к каталогу JSON")
    parser.add_argument("--at", type=datetime.fromisoformat, default=SAMPLE_AT,
                        help="Время снимка ISO 8601 со смещением")
    args = parser.parse_args()
    model = {}
    if args.model:
        try:
            model = _load_model(args.model)
        except (OSError, ValueError, OverflowError) as error:
            print(f"Обученная модель недоступна. {error}", file=sys.stderr)
            model = None
    try:
        calendar = load_catalog(args.catalog) if args.catalog else sample_catalog()
        result = rank(calendar, RankingRequest(args.at))
        eligible = {entry.card.event_id: entry.card for entry in result.candidates}
        handler = partial(_Handler, calendar=calendar, at=args.at, eligible=eligible, model=model)
        server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    except (OSError, OverflowError, ValueError) as error:
        parser.error(str(error))

    with server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
