"""Локальная браузерная демонстрация выдачи спортивных событий."""

import argparse
import json
from dataclasses import replace
from datetime import datetime, timedelta
from functools import partial
from html import escape
from math import isfinite
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .ranking import (
    BASE_FEATURE_NAMES, CONTEXT_FEATURE_NAMES, DEVICE_SPORT_PREFIX, SAMPLE_AT, TIME_SPORT_PREFIX,
    RankingRequest, SessionAction, load_catalog, rank, sample_catalog,
)


_SESSIONS = {"football": "Футбол", "hockey": "Хоккей"}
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


def _ranking_section(ranking, title, items, model_version, local_zone, previous=None):
    rows = []
    for item in items:
        card = item.card
        delta_text = ""
        finish_button = ""
        if previous is not None:
            finish_button = (
                f'<button class="finish" form="finish-event" name="finish" '
                f'value="{escape(card.event_id)}" '
                f'aria-label="Завершить событие «{escape(card.title)}»">Завершить</button>'
            )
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
              <h3>{escape(card.title)}</h3>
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


def _page(calendar, at, session, completed, eligible, model):
    sport = _SESSIONS[session]
    action = SessionAction(at - timedelta(minutes=1), sport=sport)
    completed_cards = [eligible[event_id] for event_id in sorted(completed)]
    if completed_cards:
        calendar = tuple(card for card in calendar if card.received_at <= at)
        at += timedelta(seconds=1)
        calendar += tuple(replace(card, received_at=at, status="finished")
                          for card in completed_cards)
    result = rank(calendar, RankingRequest(at, device="desktop", actions=(action,)), **model)
    popularity = _ranking_section(
        "popularity", "По популярности", result.popularity, result.model_versions["popularity"],
        at.tzinfo,
    )
    base = _ranking_section(
        "base", "Базовая модель", result.base, result.model_versions["base"], at.tzinfo,
    ) if model else ""
    layout = "rankings trained" if model else "rankings"
    comparison = result.base if model else result.popularity
    context = _ranking_section(
        "context", "С учётом контекста", result.context, result.model_versions["context"],
        at.tzinfo, previous={item.card.event_id: item.position for item in comparison},
    )
    method = (
        "Базовая и контекстная модели используют веса из отчёта. "
        "Сдвиг показывает изменение позиции относительно базовой модели."
        if model else
        "Контекстное правило работает без обученных весов. "
        "Сдвиг показывает изменение позиции относительно выдачи по популярности."
    )
    options = "".join(
        f'<button name="session" value="{key}" aria-pressed="{str(key == session).lower()}">'
        f'{label}</button>' for key, label in _SESSIONS.items()
    )
    state = "".join(
        f'<input type="hidden" name="finished" value="{escape(event_id)}">'
        for event_id in sorted(completed)
    )
    finished_notes = "".join(
        f"<li>{escape(card.title)} · Завершено</li>" for card in completed_cards
    )
    finished_list = f"<ul>{finished_notes}</ul>" if finished_notes else ""
    timestamp = at.isoformat(sep=" ", timespec="seconds")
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
      <h1>Рекомендации спортивных событий</h1>
    </header>
    <div class="controls">
      <form method="get" action="/">
        {state}
        <fieldset><legend>Контекст сессии</legend>{options}</fieldset>
      </form>
      <form method="get" action="/" id="finish-event">
        {state}<input type="hidden" name="session" value="{session}">
      </form>
      <a class="reset" href="/">Сбросить демонстрацию</a>
      <p>Просмотр раздела «{sport}» · Компьютер</p>
    </div>
    <section id="calendar" aria-labelledby="calendar-title">
      <h2 id="calendar-title">Снимок календаря</h2>
      <p><time datetime="{at.isoformat()}">{timestamp}</time> · Допущено {len(result.candidates)}
        из {len(result.candidates) + len(result.excluded)} карточек</p>
      {finished_list}
    </section>
    <div class="{layout}">{popularity}{base}{context}</div>
    <p class="method">Открытий за 24 часа нет. Выдача по популярности следует расписанию.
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
        elif target.path == "/":
            params = parse_qs(target.query)
            session = params.get("session", ["football"])[0]
            completed = set(params.get("finished", []) + params.get("finish", []))
            if session not in _SESSIONS or not completed.issubset(self.eligible):
                self.send_error(400)
                return
            content = _page(
                self.calendar, self.at, session, completed, self.eligible, self.model,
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
    try:
        calendar = load_catalog(args.catalog) if args.catalog else sample_catalog()
        model = _load_model(args.model) if args.model else {}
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
