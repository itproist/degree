from dataclasses import asdict, replace
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sports_recs.experiment import run_experiment
from sports_recs.experiment_data import Dataset, Interaction, LoggedRequest, generate_dataset
from sports_recs.ranking import CardVersion, RankingRequest


START = datetime(2026, 1, 1, tzinfo=timezone.utc)
MINUTE = timedelta(minutes=1)


def card(event_id, start=0, **kwargs):
    return CardVersion(event_id, "Футбол", "Кубок", event_id, (),
                       START + start * MINUTE, START, **kwargs)


def request(request_id, minute, *, end=105, session=None, user=None):
    ranking = RankingRequest(START + minute * MINUTE, session_id=session or request_id,
                             user_id=user)
    return LoggedRequest(request_id, ranking, START + end * MINUTE)


def interaction(request_id, event_id, kind, minute):
    return Interaction(request_id, event_id, kind, START + minute * MINUTE, position=1)


class ExperimentTest(unittest.TestCase):
    def test_quality_uses_only_opened_targets_with_prior_visible_impressions(self):
        requests = (request("observed", 85), request("unlinked", 91), request("empty", 94))
        interactions = (
            interaction("observed", "B", "impression", 86),
            interaction("observed", "B", "open", 87),
            interaction("unlinked", "A", "open", 92),
            interaction("unlinked", "A", "impression", 93),
        )
        data = Dataset((card("A"), card("B", 1)), requests, interactions,
                       START, START + 100 * MINUTE)
        report = run_experiment(data)
        test = report["periods"]["test"]
        self.assertEqual(test["labels"]["observed"], 1)
        self.assertEqual(test["labels"]["unlinked"], 1)
        self.assertEqual(test["labels"]["no_open"], 1)
        self.assertEqual(test["metrics"]["popularity"], {
            "targets": 1, "mrr_at_10": 0.5, "hit_rate_at_10": 1.0,
        })
        self.assertEqual(report["training"]["pairs"], 0)
        self.assertTrue(report["training"]["fallback_reason"])


    def test_prior_feed_open_after_refresh_counts_in_popularity_but_never_as_a_target(self):
        requests = (request("prior", 71, session="visit"),
                    request("refresh", 72, session="visit"), request("test", 85))
        interactions = (
            interaction("prior", "B", "impression", 71),
            interaction("prior", "B", "open", 73),
            interaction("test", "B", "impression", 85),
            interaction("test", "B", "open", 86),
        )
        data = Dataset((card("A"), card("B", 1)), requests, interactions,
                       START, START + 100 * MINUTE)
        periods = run_experiment(data)["periods"]
        self.assertEqual(periods["validation"]["labels"]["observed"], 0)
        self.assertEqual(periods["test"]["metrics"]["popularity"]["mrr_at_10"], 1.0)

    def test_windows_end_at_the_split_next_request_or_session_end(self):
        requests = (
            request("cross-split", 69), request("validation", 70),
            request("before-next", 85, session="repeat"),
            request("next", 87, session="repeat"),
            request("end-session", 90, end=91),
            request("five-minutes", 93),
        )
        interactions = (
            interaction("cross-split", "A", "impression", 69),
            interaction("cross-split", "A", "open", 70),
            interaction("validation", "A", "impression", 70),
            interaction("validation", "A", "open", 71),
            interaction("before-next", "A", "impression", 86),
            interaction("before-next", "A", "open", 87),
            interaction("end-session", "A", "impression", 90),
            interaction("end-session", "A", "open", 91),
            interaction("five-minutes", "A", "impression", 94),
            interaction("five-minutes", "A", "open", 98),
        )
        data = Dataset((card("A"),), requests, interactions, START, START + 100 * MINUTE)
        periods = run_experiment(data)["periods"]
        self.assertEqual(periods["train"]["labels"]["incomplete"], 1)
        self.assertEqual(periods["validation"]["labels"]["observed"], 1)
        self.assertEqual(periods["test"]["labels"]["observed"], 1)
        self.assertEqual(periods["test"]["labels"]["no_open"], 3)
        self.assertEqual(periods["test"]["slices"]["request"]["repeat"]["base"]["targets"], 0)

    def test_requests_from_different_users_with_the_same_session_id_are_independent(self):
        requests = (
            request("first", 85, session="visit", user="a"),
            request("other-user", 86, session="visit", user="b"),
            request("repeat", 89, session="visit", user="a"),
        )
        interactions = (
            interaction("first", "A", "impression", 85),
            interaction("first", "A", "open", 87),
            interaction("other-user", "A", "impression", 86),
            interaction("other-user", "A", "open", 88),
            interaction("repeat", "A", "impression", 89),
            interaction("repeat", "A", "open", 90),
        )
        data = Dataset((card("A"),), requests, interactions, START, START + 100 * MINUTE)
        test = run_experiment(data)["periods"]["test"]
        self.assertEqual(test["labels"]["observed"], 3)
        self.assertEqual(test["slices"]["request"]["first"]["base"]["targets"], 2)
        self.assertEqual(test["slices"]["request"]["repeat"]["base"]["targets"], 1)

    def test_bootstrap_groups_repeat_visits_by_user_and_anonymous_requests_by_session(self):
        requests = (
            request("first", 85, session="one", user="shared"),
            request("second", 88, session="two", user="shared"),
            request("anonymous", 91, session="shared"),
            request("anonymous-repeat", 94, session="shared"),
        )
        interactions = tuple(
            log
            for logged in requests
            for log in (
                Interaction(logged.request_id, "A", "impression", logged.ranking.at, 1),
                Interaction(logged.request_id, "A", "open", logged.ranking.at + MINUTE),
            )
        )
        for size, expected in ((2, {"users": 1}), (4, {"users": 1, "sessions": 1})):
            with self.subTest(requests=size):
                data = Dataset((card("A"),), requests[:size], interactions[:2 * size],
                               START, START + 100 * MINUTE)
                test = run_experiment(data)["periods"]["test"]
                comparison = test["context_minus_base"]
                self.assertEqual(test["metrics"]["context"]["targets"], size)
                self.assertEqual(comparison, {
                    **expected, "mrr_difference": 0.0, "confidence_interval_95": [0.0, 0.0],
                })

    def test_pairs_use_unique_eligible_alternatives_visible_strictly_before_open(self):
        requests = (request("train", 11), request("lost", 86), request("unknown", 91))
        prior = interaction("train", "B", "impression", 12)
        interactions = (
            interaction("train", "A", "impression", 11),
            prior,
            prior,
            interaction("train", "D", "impression", 12),
            interaction("train", "A", "open", 13),
            interaction("train", "C", "impression", 13),
            interaction("lost", "D", "impression", 87),
            interaction("lost", "D", "open", 88),
            interaction("unknown", "Z", "impression", 92),
            interaction("unknown", "Z", "open", 93),
        )
        versions = (card("A"), card("B"), card("C"), card("D", available=False))
        data = Dataset(versions, requests, interactions, START, START + 100 * MINUTE)
        report = run_experiment(data)
        test = report["periods"]["test"]
        self.assertEqual(report["training"]["pairs"], 1)
        self.assertEqual(test["labels"]["lost_target"], 2)
        self.assertIsNone(test["metrics"]["base"]["mrr_at_10"])
        self.assertIsNone(test["context_minus_base"]["confidence_interval_95"])
        coverage = test["coverage"]["tournaments"]
        self.assertEqual([(row["sport"], row["tournament"], row["lost_targets"]) for row in coverage],
                         [("Футбол", "Кубок", 1), (None, None, 1)])

    def test_tournament_coverage_and_slices_distinguish_sport_and_tournament(self):
        versions = (replace(card("A"), sport="X / Y", tournament="Z"),
                    replace(card("B"), sport="X", tournament="Y / Z"))
        interactions = (interaction("test", "B", "impression", 85),
                        interaction("test", "B", "open", 86))
        data = Dataset(versions, (request("test", 85),), interactions,
                       START, START + 100 * MINUTE)
        test = run_experiment(data)["periods"]["test"]
        self.assertEqual(test["coverage"]["loaded_tournaments"], 2)
        coverage = test["coverage"]["tournaments"]
        self.assertEqual([(row["sport"], row["tournament"], row["targets"]) for row in coverage],
                         [("X", "Y / Z", 1), ("X / Y", "Z", 0)])
        self.assertEqual([row["metrics"]["base"]["targets"] for row in test["slices"]["tournament"]],
                         [1, 0])

    def test_seed_reproduces_quality_and_all_ablations_use_same_training_pairs(self):
        config = {"seed": 22, "scenario": "seasonal", "days": 7}
        data = generate_dataset(**config)
        self.assertEqual(data, generate_dataset(**config))
        report = run_experiment(data, seed=22, bootstrap_samples=30)
        self.assertEqual(report, run_experiment(data, seed=22, bootstrap_samples=30))
        weights = report["training"]["weights"]
        self.assertIsNone(report["training"]["fallback_reason"])
        self.assertGreater(report["training"]["pairs"], 10)
        self.assertIn("session_sport_match", weights["context"])
        self.assertNotIn("session_sport_match", weights["without_session_actions"])
        self.assertNotIn("evening_near_start", weights["without_time"])
        self.assertNotIn("mobile_live", weights["without_device"])
        self.assertNotIn("starts_soon", weights["without_calendar"])
        self.assertNotIn("is_live", weights["without_calendar"])
        for prefix, section in (("evening_sport:", "without_time"),
                                ("mobile_sport:", "without_device")):
            full = {key for key in weights["context"] if key.startswith(prefix)}
            self.assertTrue(full)
            self.assertTrue(any(weights["context"][key] for key in full))
            self.assertTrue(full.issubset(weights["without_calendar"]))
            self.assertTrue(full.isdisjoint(weights[section]))
        test = report["periods"]["test"]
        for metrics in test["metrics"].values():
            self.assertEqual(metrics["targets"], test["labels"]["observed"])
        self.assertIsNotNone(test["context_minus_base"]["confidence_interval_95"])

    def test_replay_rejects_non_boolean_catalog_availability(self):
        data = Dataset((card("A"),), (), (), START, START + 100 * MINUTE)
        document = asdict(data)
        document["versions"][0]["available"] = "false"
        with tempfile.TemporaryDirectory() as output:
            journal = Path(output) / "journal.json"
            journal.write_text(json.dumps(document, default=datetime.isoformat), encoding="utf-8")
            replay = subprocess.run([sys.executable, "-m", "sports_recs.experiment",
                                     "--input", str(journal)], capture_output=True)
            self.assertEqual(replay.returncode, 2)

    def test_cli_preserves_input_catalog_when_an_output_uses_its_path(self):
        sample = Path(__file__).resolve().parents[1] / "sports_recs" / "sample_catalog.json"
        original = sample.read_bytes()
        with tempfile.TemporaryDirectory() as output:
            catalog = Path(output) / "catalog.json"
            for flag in ("--output", "--log", "--benchmark"):
                with self.subTest(flag=flag):
                    catalog.write_bytes(original)
                    result = subprocess.run(
                        [sys.executable, "-m", "sports_recs.experiment", "--days", "1",
                         "--bootstrap-samples", "2", "--repeats", "1",
                         "--catalog", str(catalog), flag, str(catalog)],
                        capture_output=True,
                    )
                    self.assertEqual(result.returncode, 2)
                    self.assertEqual(catalog.read_bytes(), original)

    def test_cli_separates_timings_and_replays_saved_log(self):
        with tempfile.TemporaryDirectory() as output:
            output = Path(output)
            journal, quality, timings = (output / name for name in (
                "journal.json", "quality.json", "timings.json",
            ))
            cli = [sys.executable, "-m", "sports_recs.experiment", "--bootstrap-samples", "20"]
            subprocess.run([*cli, "--days", "2", "--seed", "42", "--log", str(journal),
                            "--output", str(quality), "--benchmark", str(timings),
                            "--repeats", "2"], check=True)
            saved = json.loads(quality.read_text(encoding="utf-8"))
            replayed = subprocess.check_output([*cli, "--input", str(journal)])
            self.assertEqual(saved["periods"], json.loads(replayed)["periods"])
            measured = json.loads(timings.read_text(encoding="utf-8"))
            self.assertNotIn("measurements", saved)
            self.assertEqual(measured["repeats"], 2)
            self.assertEqual([row["cards"] for row in measured["measurements"]], [24, 240, 2400])
            self.assertTrue(all(row["p95_ms"] >= row["median_ms"] >= 0
                                for row in measured["measurements"]))


if __name__ == "__main__":
    unittest.main()
