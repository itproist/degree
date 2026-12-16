import json
import subprocess
import sys
import unittest
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from sports_recs.analysis_models import ALPHA, SESSION_SHARE, score_parts, sport_probabilities
from sports_recs.bet_data import BetDataset, BetRequest, ConfirmedBet, load_bet_dataset
from sports_recs.bet_evaluation import _label
from sports_recs.bet_ranking import REFERENCE, BetIndex, build_features, recommend
from sports_recs.line_controls import check_line
from sports_recs.ranking import CardVersion, RankingRequest, SessionAction


class BetConsoleTests(unittest.TestCase):
    def test_adaptive_weight_uses_only_prior_actions_for_visible_sports(self):
        at = datetime.fromisoformat("2026-03-19T13:00:00+03:00")
        card = CardVersion("match", "Хоккей", "НХЛ", "Матч", (), at + timedelta(hours=1),
                           at - timedelta(hours=1))
        actions = (SessionAction(at, "Хоккей"), SessionAction(at - timedelta(minutes=1), "Футбол"))
        user = RankingRequest(at, user_id="client", actions=actions)
        history = {"kind": "two_speed", "session_share": 0.0}
        adaptive = {"kind": "two_speed", "session_share": SESSION_SHARE, "evidence_scale": 2.0}
        no_signal, = build_features((card,), user, BetIndex(()), 30, analysis=True)
        self.assertEqual(no_signal.session_evidence, 0)
        self.assertEqual(score_parts(no_signal, adaptive), score_parts(no_signal, history))
        with_signal, = build_features(
            (card,), replace(user, actions=(*actions, SessionAction(at - timedelta(minutes=15), "Хоккей"))),
            BetIndex(()), 30, analysis=True,
        )
        self.assertEqual(with_signal.session_evidence, 0.5)
        self.assertAlmostEqual(score_parts(with_signal, adaptive)["session"], 0.12)

    def test_line_controls_at_start_and_receipt_and_for_restricted_client(self):
        at = datetime.fromisoformat("2026-03-19T13:00:00+03:00")
        versions = tuple(
            CardVersion(str(i), "Хоккей", "НХЛ", str(i), (), at + timedelta(minutes=60 + i),
                        at - timedelta(hours=1))
            for i in range(6)
        )
        data = BetDataset(
            versions, (), (BetRequest("original", RankingRequest(at, user_id="restricted")),
                           BetRequest("other", RankingRequest(at, user_id="control"))),
            at - timedelta(days=14), at - timedelta(days=7), at, at + timedelta(days=1),
        )
        report = check_line(data, "original")
        started, delayed, access = report["checks"]
        self.assertTrue(all(check["passed"] for check in report["checks"]))
        self.assertEqual([point["in_candidates"] for point in started["points"]], [True, False, False])
        self.assertTrue(all(point["available_in_version"] for point in started["points"]))
        self.assertTrue(delayed["points"][1]["outdated_against_source"])
        self.assertEqual(delayed["timeline"]["feed_delay_seconds"], 600)
        self.assertEqual(delayed["points"][2]["new_in_top"], ["5"])
        self.assertEqual([point["candidate_count"] for point in access["points"]], [6, 5, 6])
        with self.assertRaisesRegex(ValueError, "отсутствует контрольная запоздавшая версия"):
            check_line(data, "original", copied_versions=versions)
        update = replace(versions[0], received_at=at + timedelta(minutes=30), available=False)
        self.assertEqual(check_line(data, "original", copied_versions=(*versions, update)), report)

    def test_smoothing_uses_only_prior_stakes_and_cold_start_uses_global_share(self):
        from collections import Counter

        at = datetime.fromisoformat("2026-03-19T13:00:00+03:00")
        known = {key: CardVersion(key, sport, "Лига", key, (), at + timedelta(hours=1),
                                  at - timedelta(hours=1))
                 for key, sport in (("a", "Футбол"), ("b", "Хоккей"))}
        prior = ConfirmedBet("past", "client", "a", at - timedelta(minutes=5))
        bets = (prior, ConfirmedBet("boundary", "other", "b", at),
                ConfirmedBet("future", "other", "b", at + timedelta(minutes=1)))
        cold = sport_probabilities(known, bets, (), at, Counter(), Counter())
        self.assertAlmostEqual(cold["Футбол"][0], 2 / 3)
        fitted = sport_probabilities(known, bets, (prior,), at, Counter({"Футбол": 1}),
                                     Counter({"Хоккей": 1}))
        self.assertAlmostEqual(fitted["Футбол"][0], (1 + ALPHA * 2 / 3) / (1 + ALPHA))
        self.assertEqual(fitted["Хоккей"][1:], (0.0, 1.0))

    def test_evaluate_writes_top_five_metrics_and_cohort_accounting(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            subprocess.run(
                [sys.executable, "-m", "sports_recs", "evaluate",
                 "--bootstrap", "20", "--output", str(path)],
                check=True, capture_output=True, encoding="utf-8",
            )
            report = json.loads((path / "report.json").read_text(encoding="utf-8"))
            self.assertIn("Hit Rate@5", (path / "report.md").read_text(encoding="utf-8"))
        test = report["query_counts"]["test"]
        self.assertEqual(report["cohort_users"], 8)
        self.assertGreater(test["outside_cohort"], 0)
        self.assertEqual(test["requests"], sum(value for key, value in test.items() if key != "requests"))
        for metrics in report["test_metrics"].values():
            self.assertEqual(metrics["queries"], test["available_target"])
            self.assertLessEqual(metrics["mrr_at_5"], metrics["hit_rate_at_5"])
        self.assertIsNotNone(report["paired_comparisons"]["context_vs_history"]["hit_rate_ci95"])
        analysis = report["depth_analysis"]
        self.assertEqual(analysis["available_targets"], test["available_target"])
        self.assertEqual(analysis["observed_targets"], test["available_target"] + test["unavailable_target"])
        depths = analysis["depths"]
        self.assertEqual([row["k"] for row in depths], [1, 3, 5, 10])
        for key in ("history_hits", "context_hits"):
            self.assertEqual([row[key] for row in depths], sorted(row[key] for row in depths))
        self.assertIn("tournament", {row["dimension"] for row in report["slices"]})
        self.assertIsNotNone(report["example"])
        self.assertIsNotNone(report["worse_example"])

    def test_recommend_accepts_real_schedule_with_non_ascii_participants(self):
        result = subprocess.run(
            [sys.executable, "-m", "sports_recs", "recommend", "--sport", "Хоккей"],
            check=True, capture_output=True, encoding="utf-8",
        )
        self.assertIn("архивный снимок", result.stdout)
        self.assertIn("Bayern München", result.stdout)
        context = result.stdout.split("Правило с контекстом\n", 1)[1]
        self.assertIn("НХЛ", context.splitlines()[0])

    def test_future_bets_and_actions_are_excluded_from_features(self):
        at = datetime.fromisoformat("2026-03-19T13:00:00+03:00")
        card = CardVersion("match", "Хоккей", "НХЛ", "Матч", (), at + timedelta(hours=1),
                           at - timedelta(hours=1))
        future = at + timedelta(minutes=5)
        request = RankingRequest(at, user_id="client", actions=(SessionAction(future, "Хоккей", "НХЛ"),))
        index = BetIndex((ConfirmedBet("future", "client", card.event_id, future),))
        candidate, = build_features((card,), request, index, 30)
        self.assertEqual(candidate.base_features["sport_history"], 0)
        self.assertEqual(candidate.base_features["popularity"], 0)
        self.assertEqual(candidate.context_features["session_sport"], 0)

    def test_reference_uses_recorded_order_or_prior_popularity_for_all_candidates(self):
        at = datetime.fromisoformat("2026-03-19T13:00:00+03:00")
        cards = tuple(CardVersion(key, "Хоккей", "НХЛ", key, (), at + timedelta(hours=hours),
                                  at - timedelta(hours=2)) for key, hours in (("a", 1), ("b", 2)))
        index = BetIndex((ConfirmedBet("past", "client", "b", at - timedelta(minutes=1)),
                          ConfirmedBet("same_time", "client", "a", at),
                          ConfirmedBet("future", "client", "a", at + timedelta(minutes=1))))
        candidates = build_features(cards, RankingRequest(at), index, 30)
        models = {REFERENCE: None}
        for line_order, expected in ((("a", "b"), ["a", "b"]), (("a",), ["b", "a"]), ((), ["b", "a"])):
            with self.subTest(line_order=line_order):
                result = recommend(candidates, models, line_order=line_order)[REFERENCE]
                self.assertEqual([item.card.event_id for item in result], expected)

    def test_schedule_only_supplies_candidates_and_history_supplies_preferences(self):
        at = datetime.fromisoformat("2026-03-19T13:00:00+03:00")
        upcoming = CardVersion("new", "Хоккей", "НХЛ", "Новый матч", (), at + timedelta(hours=1),
                               at - timedelta(hours=1))
        old = CardVersion("old", "Хоккей", "НХЛ", "Прошлый матч", (), at - timedelta(days=1),
                          at - timedelta(days=2), status="finished")
        index = BetIndex((ConfirmedBet("earlier", "client", old.event_id, at - timedelta(days=2)),))
        candidate, = build_features((upcoming,), RankingRequest(at, user_id="client"), index, 30,
                                    history_calendar=(old,))
        self.assertEqual(candidate.card, upcoming)
        self.assertGreater(candidate.base_features["sport_history"], 0)

    def test_imported_bet_is_attributed_once_to_the_latest_request(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.json"
            path.write_text(json.dumps({
                "start": "2026-03-01T00:00:00+03:00",
                "validation_start": "2026-03-11T00:00:00+03:00",
                "test_start": "2026-03-18T00:00:00+03:00",
                "end": "2026-03-20T00:00:00+03:00",
                "versions": [],
                "requests": [
                    {"request_id": "first", "user_id": "client", "session_id": "a",
                     "at": "2026-03-19T13:00:00+03:00"},
                    {"request_id": "second", "user_id": "client", "session_id": "b",
                     "at": "2026-03-19T13:05:00+03:00"},
                ],
                "bets": [{"bet_id": "bet", "user_id": "client", "event_id": "match",
                          "at": "2026-03-19T13:10:00+03:00"}],
            }), encoding="utf-8")
            data = load_bet_dataset(path)
        rows, counts = _label(data, BetIndex(data.bets), {"client"}, timedelta(minutes=30))
        self.assertEqual([(row.request_id, row.target) for row in rows["test"]], [("second", "match")])
        self.assertEqual(counts["test"]["no_bet"], 1)
