"""Импорт синтетического журнала с зарегистрированными пользователями и порядком линии."""

from dataclasses import replace
from datetime import datetime, time, timedelta, timezone

from .experiment_data import Dataset, Interaction, LoggedRequest
from .ranking import CardVersion, RankingRequest, SessionAction


def _utc(value):
    if not isinstance(value, datetime):
        raise ValueError(f"В книге ожидается дата Excel, получено {value!r}")
    return value.replace(tzinfo=timezone.utc)


def _day(value):
    return datetime.combine(value.date(), time.min, timezone.utc)


def load_workbook_journal(path):
    try:
        from openpyxl import load_workbook
    except ImportError as error:
        raise ValueError("Для импорта Excel требуется пакет openpyxl") from error

    book = load_workbook(path, read_only=True, data_only=True)

    def rows(sheet, width):
        return book[sheet].iter_rows(min_row=6, min_col=2, max_col=width + 1, values_only=True)

    try:
        users = {user: (_utc(registered), offset) for user, registered, offset
                 in rows("Пользователи", 3)}
        versions, events = [], set()
        for event, sport, tournament, first, second, available, start, finish in rows("События", 8):
            available, start, finish = map(_utc, (available, start, finish))
            if event in events or not available < start < finish:
                raise ValueError(f"Некорректный календарь события {event}")
            events.add(event)
            card = CardVersion(event, sport, tournament, f"{first} — {second}",
                               (first, second), start, available,
                               format="individual" if sport == "Теннис" else "team")
            versions.extend((card, replace(card, received_at=start, status="live"),
                             replace(card, received_at=finish, status="finished", available=False)))

        requests, by_request, periods = [], {}, {}
        for key, user, session, _, at, end, device, sport, action, period in rows("Запросы", 10):
            at = _utc(at)
            registered, offset = users[user]
            actions = (SessionAction(_utc(action), sport),) if action else ()
            if registered >= at or any(item.at >= at for item in actions):
                raise ValueError(f"Нарушена хронология запроса {key}")
            logged = LoggedRequest(key, RankingRequest(
                at, user_id=user, device={"Смартфон": "mobile", "Компьютер": "desktop"}[device],
                session_id=session, local_utc_offset_minutes=offset, actions=actions,
            ), _utc(end))
            requests.append(logged)
            by_request[key] = logged
            periods[key] = period

        interactions, line = [], {}
        for key, user, session, event, position, _, _, _, shown, opened in rows("Показы", 10):
            request = by_request[key]
            shown = _utc(shown)
            order = line.setdefault(key, {})
            if (request.ranking.user_id != user or request.ranking.session_id != session
                    or event not in events or event in order or position in order.values()
                    or not request.ranking.at <= shown < request.session_end):
                raise ValueError(f"Некорректный показ {key} / {event}")
            order[event] = position
            interactions.append(Interaction(key, event, "impression", shown, position))
            if opened is not None:
                opened = _utc(opened)
                if not shown < opened < request.session_end:
                    raise ValueError(f"Некорректное открытие {key} / {event}")
                interactions.append(Interaction(key, event, "open", opened, position))
    finally:
        book.close()

    names = ("Обучение", "Проверка", "Тест")
    if set(periods.values()) != set(names) or set(line) != set(by_request):
        raise ValueError("Нужны три периода и позиции линии для каждого запроса")
    boundaries = tuple(min(_day(r.ranking.at) for r in requests if periods[r.request_id] == name)
                       for name in names)
    end = _day(max(r.ranking.at for r in requests)) + timedelta(days=1)
    for r in requests:
        index = names.index(periods[r.request_id])
        if not boundaries[index] <= r.ranking.at < (*boundaries, end)[index + 1]:
            raise ValueError("Периоды в книге должны идти последовательно по календарным дням")
    return Dataset(tuple(versions), tuple(requests), tuple(interactions), boundaries[0], end), line, boundaries[1:]
