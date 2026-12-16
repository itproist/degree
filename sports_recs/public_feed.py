"""Загрузка расписаний спортивных событий."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.request import Request, urlopen

from .ranking import parse_catalog


SNAPSHOT = Path(__file__).with_name("public_schedule.json")
OPENLIGA = "https://api.openligadb.de/getmatchdata"
NHL = "https://api-web.nhle.com/v1/schedule"
ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
_USER_AGENT = "SportsRecsResearch/1.0 (https://github.com/itproist/degree)"
_LEAGUES = {"ucl": "Лига чемпионов", "bl1": "Бундеслига", "epl": "АПЛ"}


def _read(url):
    with urlopen(Request(url, headers={"User-Agent": _USER_AGENT}), timeout=12) as response:
        return json.load(response)


def _fixture(event_id, teams, sport, tournament, starts, at, source, status="scheduled"):
    return {
        "event_id": event_id, "sport": sport, "tournament": tournament,
        "title": " — ".join(teams), "participants": teams,
        "starts_at": starts.isoformat(), "received_at": at.isoformat(), "status": status,
    }, source


def _openliga(url, league, at, end, archived):
    fixtures = []
    for row in _read(url):
        starts = datetime.fromisoformat(row["matchDateTimeUTC"].replace("Z", "+00:00"))
        if not at <= starts < end or (not archived and row.get("matchIsFinished")):
            continue
        teams = [row[key]["teamName"] for key in ("team1", "team2")]
        fixtures.append(_fixture(f"openliga-{row['matchID']}", teams, "Футбол", _LEAGUES[league],
                                 starts, at, url))
    return fixtures


def _nhl(url, at, end, archived):
    fixtures = []
    for day in _read(url)["gameWeek"]:
        for game in day["games"]:
            starts = datetime.fromisoformat(game["startTimeUTC"].replace("Z", "+00:00"))
            if game["gameScheduleState"] != "OK":
                continue
            live = not archived and game["gameState"] in ("LIVE", "CRIT")
            scheduled = at <= starts < end and (archived or game["gameState"] in ("FUT", "PRE"))
            if not (scheduled or (live and at - timedelta(hours=6) <= starts <= at)):
                continue
            teams = [" ".join((game[key]["placeName"]["default"], game[key]["commonName"]["default"]))
                     for key in ("homeTeam", "awayTeam")]
            match_url = game.get("gameCenterLink")
            source = "https://www.nhl.com" + match_url if match_url else url
            fixtures.append(_fixture(f"nhl-{game['id']}", teams, "Хоккей", "НХЛ",
                                     starts, at, source, "live" if live else "scheduled"))
    return fixtures


def _nba(url, at, end, archived):
    fixtures = []
    for game in _read(url)["events"]:
        starts = datetime.fromisoformat(game["date"].replace("Z", "+00:00"))
        state = game["status"]["type"]
        live = not archived and state["state"] == "in" and at - timedelta(hours=5) <= starts <= at
        scheduled = at <= starts < end and (archived or state["name"] == "STATUS_SCHEDULED")
        cancelled = state["name"] in ("STATUS_CANCELED", "STATUS_POSTPONED", "STATUS_SUSPENDED")
        if cancelled or not (scheduled or live):
            continue
        competition, = game["competitions"]
        teams = {row["homeAway"]: row["team"]["displayName"] for row in competition["competitors"]}
        source = f"https://www.espn.com/nba/game/_/gameId/{game['id']}"
        fixtures.append(_fixture(f"nba-{game['id']}", [teams["home"], teams["away"]],
                                 "Баскетбол", "НБА", starts, at, source,
                                 "live" if live else "scheduled"))
    return fixtures


def fetch_snapshot(at, *, days, archived):
    end = at + timedelta(days=days)
    season = at.year if at.month >= 7 else at.year - 1
    urls = {key: f"{OPENLIGA}/{key}/{season}" for key in _LEAGUES}
    hockey_day = (at.astimezone(timezone.utc) - timedelta(days=1)).date()
    urls["nhl"] = f"{NHL}/{hockey_day}"
    nba_days = (end.astimezone(timezone.utc).date() - hockey_day).days
    for day in range(nba_days + 1):
        date = hockey_day + timedelta(days=day)
        urls[f"nba-{date}"] = f"{ESPN}?dates={date:%Y%m%d}"
    warnings = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {key: pool.submit(_openliga, urls[key], key, at, end, archived) for key in _LEAGUES}
        jobs["nhl"] = pool.submit(_nhl, urls["nhl"], at, end, archived)
        for key in urls:
            if key.startswith("nba-"):
                jobs[key] = pool.submit(_nba, urls[key], at, end, archived)
        fixtures = {}
        for key, job in jobs.items():
            try:
                for event, source in job.result():
                    fixtures[event["event_id"]] = (event, source)
            except (OSError, ValueError, KeyError, TypeError) as error:
                warnings.append(f"{key}: {error}")
        if not fixtures:
            raise ValueError("Календари не вернули событий на выбранный период. " + " ".join(warnings))
        entries = sorted(fixtures.values(), key=lambda entry: (entry[0]["starts_at"], entry[0]["event_id"]))
    return {
        "as_of": at.isoformat(), "period_end": end.isoformat(), "archived": archived,
        "sources": urls, "warnings": warnings,
        "events": [row for row, _ in entries],
        "event_sources": {row["event_id"]: source for row, source in entries},
    }


def load_public_schedule(path):
    with path.open(encoding="utf-8-sig") as file:
        document = json.load(file)
    at = datetime.fromisoformat(document["as_of"])
    if at.utcoffset() is None:
        raise ValueError("У времени снимка должно быть смещение UTC")
    return parse_catalog(document["events"]), at, document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Сохранить нормализованный снимок JSON")
    parser.add_argument("--as-of", type=datetime.fromisoformat,
                        help="Начало архивного окна ISO 8601 со смещением")
    parser.add_argument("--days", type=int, default=5, choices=range(1, 7), metavar="1..6")
    args = parser.parse_args()
    at = args.as_of or datetime.now(timezone.utc).astimezone()
    if at.utcoffset() is None or at > datetime.now(timezone.utc):
        parser.error("Укажите прошедшее время со смещением UTC")
    try:
        document = fetch_snapshot(at, days=args.days, archived=args.as_of is not None)
        # Exclusive creation keeps a checked-in snapshot or user file safe.
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(document, file, ensure_ascii=False, indent=2)
            file.write("\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Матчей: {len(document['events'])}")
    for warning in document["warnings"]:
        print(warning)


if __name__ == "__main__":
    main()
