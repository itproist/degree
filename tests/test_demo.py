from contextlib import contextmanager
from html import unescape
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from urllib.parse import urlencode


@contextmanager
def serve(*args):
    with subprocess.Popen(
        [sys.executable, "-B", "-m", "sports_recs.demo", "--port", "0", *args],
        cwd=Path(__file__).resolve().parents[1],
        stdout=subprocess.PIPE,
        text=True,
    ) as process:
        try:
            url = process.stdout.readline().strip()
            if not url.startswith("http://127.0.0.1:"):
                raise RuntimeError(f"Демонстрация не запустилась ({process.poll()})")
            yield url
        finally:
            process.terminate()


def page_at(url, query=""):
    with urlopen(url + query, timeout=5) as response:
        return response.read().decode("utf-8")


def event_order(page, ranking):
    section = page.split(f'id="{ranking}"', 1)[1].split("</section>", 1)[0]
    return re.findall(r'data-event="([^"]+)"', section)


class DemoTests(unittest.TestCase):
    def test_two_sessions_reorder_the_same_calendar(self):
        with serve() as url:
            football = page_at(url, "?session=football")
            hockey = page_at(url, "?session=hockey")

        scheduled = ["football-1", "hockey-1", "ski-1", "football-2"]
        self.assertEqual(event_order(football, "popularity"), scheduled)
        self.assertEqual(event_order(hockey, "popularity"), scheduled)
        self.assertEqual(event_order(football, "context"), ["football-1", "football-2", "hockey-1", "ski-1"])
        self.assertEqual(event_order(hockey, "context"), ["hockey-1", "football-1", "ski-1", "football-2"])
        self.assertIn("context-rule-v1", hockey)
        self.assertIn("Сдвиг +1", hockey)
        self.assertEqual(re.findall(r"<time [^>]+>[^<]+</time>", football),
                         re.findall(r"<time [^>]+>[^<]+</time>", hockey))

    def test_experiment_weights_select_trained_rankings_in_the_browser(self):
        with TemporaryDirectory() as directory:
            model = Path(directory) / "quality.json"
            model.write_text(json.dumps({"training": {"weights": {
                "base": {"starts_soon": -1.0},
                "context": {"session_sport_match": -1.0},
            }}}), encoding="utf-8")
            with serve("--model", str(model)) as url:
                page = page_at(url, "?session=football")

        self.assertIn("base-weights-v1", page)
        self.assertIn("context-weights-v1", page)
        self.assertEqual(event_order(page, "base"), ["football-2", "ski-1", "hockey-1", "football-1"])
        self.assertEqual(event_order(page, "context"), ["hockey-1", "ski-1", "football-1", "football-2"])

    def test_unavailable_models_fall_back_to_popularity_and_preserve_filters(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            invalid = directory / "invalid.json"
            invalid.write_text(json.dumps({"training": {"weights": {
                "base": {"starts_soon": "0"},
                "context": {"session_sport_match": 1.0},
            }}}), encoding="utf-8")
            overflowing = directory / "overflowing.json"
            overflowing.write_text(json.dumps({"training": {"weights": {
                "base": {"participant_count": 1.7e308},
                "context": {"session_sport_match": 1.0},
            }}}), encoding="utf-8")
            for model in (directory / "missing.json", invalid, overflowing):
                with self.subTest(model=model.name):
                    with serve("--model", str(model)) as url:
                        section = "sport?" + urlencode({"sport": "Футбол"})
                        page = page_at(url, section)
                        self.assertEqual(event_order(page, "popularity"), ["football-1", "football-2"])
                        self.assertIn("Обученная модель недоступна", page)
                        self.assertNotIn('id="base"', page)
                        self.assertNotIn('id="context"', page)
                        self.assertIn('name="finish" value="football-1"', page)
                        finished = page_at(url, section + "&finish=football-1")
                        self.assertEqual(event_order(finished, "popularity"), ["football-2"])

    def test_completion_removes_cards_and_reset_restores_the_calendar(self):
        with serve() as url:
            hockey = page_at(url, "?session=hockey")
            self.assertIn('name="finish" value="hockey-1"', hockey)
            first_finish = page_at(url, "?session=hockey&finish=hockey-1")
            self.assertEqual(event_order(first_finish, "popularity"), ["football-1", "ski-1", "football-2"])
            self.assertEqual(event_order(first_finish, "context"), ["football-1", "ski-1", "football-2"])
            self.assertIn("Барсы — Полюс", first_finish.split('<section id="calendar"', 1)[1])
            self.assertIn('name="finished" value="hockey-1"', first_finish)
            switched = page_at(url, "?session=football&finished=hockey-1")
            self.assertEqual(event_order(switched, "context"), ["football-1", "football-2", "ski-1"])

            empty = page_at(url, "?session=hockey&finished=hockey-1"
                                 "&finished=football-1&finished=football-2&finish=ski-1")
            self.assertEqual(event_order(empty, "popularity"), [])
            self.assertEqual(event_order(empty, "context"), [])
            self.assertIn("Нет событий для показа.", empty)
            self.assertIn('href="/">Сбросить демонстрацию</a>', empty)

            reset = page_at(url)
            self.assertEqual(event_order(reset, "context"), ["football-1", "hockey-1", "ski-1", "football-2"])

    def test_sections_and_card_links_preserve_context_and_filters(self):
        def href(page, path, text=None):
            links = re.findall(r'href="([^"]+)"[^>]*>([^<]+)', page)
            return next(unescape(url).lstrip("/") for url, label in links
                        if url.startswith(path) and (text is None or label.strip() == text))

        with serve("--at", "2026-12-16T20:31:00+03:00") as url:
            home = page_at(url)
            sport = page_at(url, href(home, "/sport?", "Футбол"))
            self.assertEqual(event_order(sport, "popularity"), ["football-1", "football-2"])
            tournament = page_at(url, "/tournament?".lstrip("/") + urlencode({
                "sport": "Футбол", "tournament": "Северная футбольная лига",
            }))
            self.assertEqual(event_order(tournament, "popularity"), ["football-1", "football-2"])
            live = page_at(url, href(home, "/live?"))
            self.assertEqual(event_order(live, "context"), ["football-2"])

            first = page_at(url, href(sport, "/event?", "Север — Маяк"))
            self.assertEqual(event_order(first, "context"), ["football-2"])
            second = page_at(url, href(first, "/event?", "Маяк — Атлас"))
            self.assertEqual(event_order(second, "context"), ["football-1"])
            after = page_at(url, href(second, "/?"))
            self.assertIn("Контекст «Футбол»", after)
            self.assertEqual(event_order(after, "popularity")[:2], ["football-1", "football-2"])
            self.assertIn("Контекст «Без действий»", page_at(url))

            no_related = page_at(url, href(home, "/event?", "Спринт"))
            self.assertEqual(event_order(no_related, "context"), [])


    def test_an_empty_input_catalog_shows_the_empty_state(self):
        with TemporaryDirectory() as directory:
            catalog = Path(directory) / "empty.json"
            catalog.write_text("[]", encoding="utf-8")
            with serve("--catalog", str(catalog)) as url:
                empty = page_at(url)

        self.assertEqual(event_order(empty, "popularity"), [])
        self.assertEqual(event_order(empty, "context"), [])
        self.assertEqual(empty.count("Нет событий для показа."), 2)
