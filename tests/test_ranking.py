import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from sports_recs.ranking import CardVersion, Opening, RankingRequest, SessionAction, load_catalog, rank


NOW = datetime(2026, 12, 16, 15, tzinfo=timezone.utc)


def card(event_id, **changes):
    return replace(
        CardVersion(event_id, "Футбол", "Кубок", event_id, ("А", "Б"),
                    NOW + timedelta(hours=2), NOW - timedelta(hours=1)),
        **changes,
    )


class RankingTests(TestCase):
    def test_latest_known_version_controls_eligibility(self):
        scheduled = card("match")
        complete = replace(scheduled, received_at=NOW + timedelta(minutes=5),
                           status="finished")
        other = card("live", status="live", received_at=NOW, format="individual")
        calendar = [complete, other, scheduled, scheduled]

        before = rank(calendar, RankingRequest(NOW))
        after = rank(calendar, RankingRequest(complete.received_at))

        self.assertEqual([item.card.event_id for item in before.base], ["live", "match"])
        self.assertEqual([item.card.event_id for item in after.base], ["live"])
        self.assertEqual([(item.card.event_id, item.reason) for item in after.excluded],
                         [("match", "ineligible_status")])


    def test_popularity_uses_the_previous_24_hours(self):
        early = card("early", starts_at=NOW + timedelta(hours=1))
        later = card("later")
        openings = (
            Opening("later", NOW - timedelta(hours=24)),
            Opening("early", NOW - timedelta(hours=24, seconds=1)),
            Opening("early", NOW),
            Opening("early", NOW + timedelta(seconds=1)),
        )
        result = rank([early, later], RankingRequest(NOW, k=1), openings)
        self.assertEqual([(item.card.event_id, item.score) for item in result.popularity],
                         [("later", 1.0)])


    def test_session_changes_only_context_ranking_and_ignores_future_actions(self):
        football = card("1-football")
        hockey = card("2-hockey", sport="Хоккей", tournament="Новый турнир")
        past = SessionAction(NOW - timedelta(minutes=1), hockey.sport, hockey.tournament)
        future = SessionAction(NOW, football.sport, football.tournament)
        current_opening = Opening(hockey.event_id, past.at, "visitor", "current")
        request = RankingRequest(NOW, user_id="visitor", device="mobile",
                                 actions=(past, future), session_id="current")
        openings = (current_opening, Opening(football.event_id, past.at))
        result = rank([football, hockey], request, openings)

        self.assertEqual(result.base[0].card.event_id, football.event_id)
        self.assertEqual(result.context[0].card.event_id, hockey.event_id)
        self.assertEqual(result.popularity[0].card.event_id, football.event_id)
        self.assertEqual({candidate.card.event_id for candidate in result.candidates},
                         {football.event_id, hockey.event_id})
        self.assertEqual(result, rank([hockey, football], request, openings))


    def test_base_can_use_prior_visits_without_using_current_session_openings(self):
        football = card("1-football")
        hockey = card("2-hockey", sport="Хоккей", tournament="Новый турнир")
        historic = card("old", sport=hockey.sport, tournament=hockey.tournament,
                        status="finished")
        request = RankingRequest(NOW, user_id="visitor", session_id="current")
        openings = (
            Opening(football.event_id, NOW - timedelta(hours=25), "visitor", "current"),
            Opening(historic.event_id, NOW - timedelta(days=2), "visitor", "previous"),
        )
        result = rank([football, hockey, historic], request, openings)
        self.assertEqual(result.base[0].card.event_id, hockey.event_id)
        self.assertEqual(result.popularity[0].card.event_id, football.event_id)

    def test_weighted_models_can_consume_candidate_features(self):
        football = card("1-football")
        hockey = card("2-hockey", sport="Хоккей", tournament="Новый турнир")
        action = SessionAction(NOW - timedelta(minutes=1), sport=hockey.sport)
        result = rank(
            [football, hockey], RankingRequest(NOW, actions=(action,)),
            base_weights={}, context_weights={"session_sport_match": 5.0},
        )
        self.assertEqual(result.base[0].card.event_id, football.event_id)
        self.assertEqual((result.context[0].card.event_id, result.context[0].score),
                         (hockey.event_id, 5.0))

    def test_unknown_local_offset_does_not_activate_evening_features(self):
        evening = NOW + timedelta(hours=5)
        event = card("match", starts_at=evening)
        unknown = RankingRequest(evening)
        known_utc = RankingRequest(evening, local_utc_offset_minutes=0)

        self.assertIsNone(unknown.local_utc_offset_minutes)
        for request, expected in ((unknown, 0.0), (known_utc, 1.0)):
            with self.subTest(offset=request.local_utc_offset_minutes):
                features = rank([event], request).candidates[0].context_features
                self.assertEqual(features["evening_near_start"], expected)
                self.assertEqual(features["evening_sport:Футбол"], expected)

    def test_empty_calendar_and_reasons_for_non_event_cards(self):
        season = card("season", kind="season_outcome", format="multiple", participants=())
        disabled = card("blocked", available=False)
        future = card("future", received_at=NOW + timedelta(seconds=1))
        empty = rank([], RankingRequest(NOW))
        result = rank([season, disabled, future], RankingRequest(NOW))
        self.assertEqual((empty.candidates, empty.excluded), ((), ()))
        self.assertEqual(result.candidates, ())
        self.assertEqual([(item.card.event_id, item.reason) for item in result.excluded],
                         [("blocked", "unavailable"), ("season", "season_outcome")])


    def test_json_catalog_preserves_tournaments_and_normalizes_offsets(self):
        rows = [{
            "event_id": "race", "sport": "Биатлон", "tournament": "Снежный кубок",
            "title": "Спринт", "participants": ["А", "Б", "В"], "format": "multiple",
            "starts_at": "2026-12-16T18:30:00+03:00",
            "received_at": "2026-12-16T17:00:00+03:00",
        }]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "catalog.json"
            path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            result = rank(load_catalog(path), RankingRequest(NOW))

        candidate = result.popularity[0].card
        self.assertEqual((candidate.tournament, candidate.format, candidate.starts_at),
                         ("Снежный кубок", "multiple", NOW + timedelta(minutes=30)))
