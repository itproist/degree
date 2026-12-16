from contextlib import contextmanager
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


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
            football = page_at(url)
            hockey = page_at(url, "?session=hockey")

        scheduled = ["football-1", "hockey-1", "ski-1"]
        self.assertEqual(event_order(football, "popularity"), scheduled)
        self.assertEqual(event_order(hockey, "popularity"), scheduled)
        self.assertEqual(event_order(football, "context"), scheduled)
        self.assertEqual(event_order(hockey, "context"), ["hockey-1", "football-1", "ski-1"])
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
                page = page_at(url)

        self.assertIn("base-weights-v1", page)
        self.assertIn("context-weights-v1", page)
        self.assertEqual(event_order(page, "base"), ["ski-1", "hockey-1", "football-1"])
        self.assertEqual(event_order(page, "context"), ["hockey-1", "ski-1", "football-1"])

    def test_model_rejects_non_numeric_weights_before_starting_the_server(self):
        with TemporaryDirectory() as directory:
            model = Path(directory) / "quality.json"
            model.write_text(json.dumps({"training": {"weights": {
                "base": {"starts_soon": "0"},
                "context": {"session_sport_match": 1.0},
            }}}), encoding="utf-8")
            process = subprocess.run(
                [sys.executable, "-B", "-m", "sports_recs.demo", "--port", "0",
                 "--model", str(model)], timeout=5, capture_output=True,
            )
        self.assertEqual(process.returncode, 2)
        self.assertNotIn(b"http://", process.stdout)
        self.assertIn(b"base.starts_soon", process.stderr)

    def test_completion_removes_cards_and_reset_restores_the_calendar(self):
        with serve() as url:
            hockey = page_at(url, "?session=hockey")
            self.assertIn('name="finish" value="hockey-1"', hockey)
            first_finish = page_at(url, "?session=hockey&finish=hockey-1")
            self.assertEqual(event_order(first_finish, "popularity"), ["football-1", "ski-1"])
            self.assertEqual(event_order(first_finish, "context"), ["football-1", "ski-1"])
            self.assertIn("Барсы — Полюс", first_finish.split('<section id="calendar"', 1)[1])
            self.assertIn('name="finished" value="hockey-1"', first_finish)
            switched = page_at(url, "?session=football&finished=hockey-1")
            self.assertEqual(event_order(switched, "context"), ["football-1", "ski-1"])

            empty = page_at(url, "?session=hockey&finished=hockey-1"
                                 "&finished=football-1&finish=ski-1")
            self.assertEqual(event_order(empty, "popularity"), [])
            self.assertEqual(event_order(empty, "context"), [])
            self.assertIn("Нет событий для показа.", empty)
            self.assertIn('href="/">Сбросить демонстрацию</a>', empty)

            reset = page_at(url)
            self.assertEqual(event_order(reset, "context"), ["football-1", "hockey-1", "ski-1"])


    def test_an_empty_input_catalog_shows_the_empty_state(self):
        with TemporaryDirectory() as directory:
            catalog = Path(directory) / "empty.json"
            catalog.write_text("[]", encoding="utf-8")
            with serve("--catalog", str(catalog)) as url:
                empty = page_at(url)

        self.assertEqual(event_order(empty, "popularity"), [])
        self.assertEqual(event_order(empty, "context"), [])
        self.assertEqual(empty.count("Нет событий для показа."), 2)
