"""Чтение полей эксперимента из Excel-журнала ставок."""

from collections import defaultdict
from datetime import datetime, timedelta, timezone


_HEADERS = {
    "Ставки": ("ID ставки", "Подтверждена в", "ID клиента", "ФИО", "Вид спорта",
               "Турнир", "Матч", "ID события", "Рынок", "Выбор", "Коэф.", "Сумма",
               "Расчёт ставки", "Выплата", "Итог", "Подтверждение"),
    "Линия": ("ID события", "Вид спорта", "Турнир", "Матч", "Начало события",
               "Время снимка", "Статус события", "Доступно"),
    "Запросы": ("ID запроса", "ID клиента", "ID сессии", "Время запроса", "Устройство",
                "Время действия", "Спорт действия", "Турнир действия"),
}
_SETTINGS = ("Смещение от UTC, минут", "Начало обучения", "Начало настройки",
             "Начало теста", "Конец наблюдения")
SIMULATED_BETS = "Смоделированные ставки на реальные матчи"


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} требуется указать текстом")
    return value.strip()


def _date(value, offset):
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.strip())
        except ValueError as error:
            raise ValueError("укажите дату и время Excel или ISO 8601") from error
    if not isinstance(value, datetime):
        raise ValueError("укажите дату и время")
    return (value if value.tzinfo else value.replace(tzinfo=offset)).isoformat()


def _choice(value, choices, label):
    if value not in choices:
        raise ValueError(f"{label} — допустимые значения {', '.join(choices)}")
    return value


def _bet(row, offset):
    status = _choice(row["Подтверждение"], ("Подтверждена", "Черновик"), "Подтверждение")
    if status == "Черновик":
        return None
    return {"bet_id": _text(row["ID ставки"], "ID ставки"),
            "user_id": _text(row["ID клиента"], "ID клиента"),
            "event_id": _text(row["ID события"], "ID события"),
            "at": _date(row["Подтверждена в"], offset)}


def _version(row, offset):
    return {"event_id": _text(row["ID события"], "ID события"),
            "sport": _text(row["Вид спорта"], "Вид спорта"),
            "tournament": _text(row["Турнир"], "Турнир"),
            "title": _text(row["Матч"], "Матч"),
            "participants": [],
            "starts_at": _date(row["Начало события"], offset),
            "received_at": _date(row["Время снимка"], offset),
            "status": _choice(row["Статус события"], ("scheduled", "live", "finished",
                                                      "postponed", "cancelled"), "Статус события"),
            "available": _choice(row["Доступно"], ("Да", "Нет"), "Доступно") == "Да"}


def _request(row, offset):
    at = _date(row["Время запроса"], offset)
    result = {"request_id": _text(row["ID запроса"], "ID запроса"),
              "user_id": _text(row["ID клиента"], "ID клиента"),
              "session_id": _text(row["ID сессии"], "ID сессии"),
              "at": at}
    if row["Устройство"] is not None:
        result["device"] = _choice(row["Устройство"], ("mobile", "desktop", "tablet"), "Устройство")
    if any(row[key] is not None for key in ("Время действия", "Спорт действия", "Турнир действия")):
        action_at = _date(row["Время действия"], offset)
        if datetime.fromisoformat(action_at) >= datetime.fromisoformat(at):
            raise ValueError("время действия должно предшествовать времени запроса")
        tournament = row["Турнир действия"]
        result["actions"] = [{"at": action_at, "sport": _text(row["Спорт действия"], "Спорт действия"),
                              "tournament": _text(tournament, "Турнир действия") if tournament else None}]
    return result


def _rows(workbook, name, parse, offset):
    headers = _HEADERS[name]
    worksheet = workbook[name]
    rows = worksheet.iter_rows(min_row=7, min_col=2, max_col=1 + len(headers), values_only=True)
    if next(rows, ()) != headers:
        raise ValueError(f"Лист «{name}», строка 7 — изменены заголовки Excel-шаблона")
    results = []
    for number, values in enumerate(rows, start=8):
        row = dict(zip(headers, values))
        if not any(value is not None and value != "" for key, value in row.items()
                   if key not in {"Выплата", "Итог"}):
            continue
        try:
            item = parse(row, offset)
        except (ValueError, TypeError) as error:
            raise ValueError(f"Лист «{name}», строка {number} — {error}") from error
        if item is not None:
            results.append(item)
    return results


def _read_positions(workbook, requests):
    name = "Порядок линии"
    if name not in workbook.sheetnames:
        return
    worksheet = workbook[name]
    rows = worksheet.iter_rows(min_row=7, min_col=2, max_col=4, values_only=True)
    if next(rows, ()) != ("ID запроса", "ID события", "Место в линии"):
        raise ValueError(f"Лист «{name}», строка 7 — проверьте заголовки")
    by_id = {row["request_id"]: row for row in requests}
    positions = defaultdict(dict)
    events = defaultdict(set)
    for number, (request, event, rank) in enumerate(rows, 8):
        if request is None and event is None and rank is None:
            continue
        try:
            request = _text(request, "ID запроса")
            event = _text(event, "ID события")
            if request not in by_id:
                raise ValueError("ID запроса отсутствует на листе «Запросы»")
            if type(rank) is not int or rank < 1:
                raise ValueError("Место в линии должно быть положительным целым числом")
            if rank in positions[request] or event in events[request]:
                raise ValueError("дубликат события или места в рамках запроса")
        except ValueError as error:
            raise ValueError(f"Лист «{name}», строка {number} — {error}") from error
        positions[request][rank] = event
        events[request].add(event)
    for request, order in positions.items():
        by_id[request]["line_order"] = [order[rank] for rank in sorted(order)]


def read_bet_workbook(path):
    try:
        from openpyxl import load_workbook
    except ImportError as error:
        raise ValueError("Для импорта Excel установите openpyxl: python -m pip install openpyxl") from error

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        required = (*_HEADERS, "Настройки")
        missing = [name for name in required if name not in workbook.sheetnames]
        if missing:
            raise ValueError(f"В книге отсутствуют листы {', '.join(missing)}")
        settings = list(workbook["Настройки"].iter_rows(
            min_row=6, max_row=10, min_col=2, max_col=3, values_only=True,
        ))
        if tuple(label for label, _ in settings) != _SETTINGS:
            raise ValueError("Лист «Настройки» — изменены названия параметров")
        minutes = settings[0][1]
        if type(minutes) is not int or not -720 <= minutes <= 840:
            raise ValueError("Лист «Настройки», C6 — укажите смещение от UTC целым числом минут")
        offset = timezone(timedelta(minutes=minutes))
        result = {}
        for number, (key, (_, value)) in enumerate(zip(
                ("start", "validation_start", "test_start", "end"), settings[1:]), start=7):
            try:
                result[key] = _date(value, offset)
            except ValueError as error:
                raise ValueError(f"Лист «Настройки», C{number} — {error}") from error
        result["bets"] = _rows(workbook, "Ставки", _bet, offset)
        result["versions"] = _rows(workbook, "Линия", _version, offset)
        result["requests"] = _rows(workbook, "Запросы", _request, offset)
        _read_positions(workbook, result["requests"])
        result["simulated_bets"] = workbook["Настройки"]["C12"].value == SIMULATED_BETS
        return result
    finally:
        workbook.close()
