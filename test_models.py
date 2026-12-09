from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from benchmark import compare
from data import infer_offense
from espn import match_forecast
from improve import bootstrap, features
from live import forecast, pickcenter_home_spread, pretip_home_spread, probability_to_elo_edge, read_plays
from pace import posterior_pace
from possession import DURATIONS, RegulationSimulator
from pregame_prior import anchored_probability, espn_pregame_probability
from regulation_archive import opening_possessions
from rolling_elo import freeze_ratings
from score_live import evaluate_files, matched_forecasts
from sequence_model import shooting_prior, substituted_form
from shooting import filter_form


class ModelTests(unittest.TestCase):
    def test_pregame_prior_matches_teams_and_requires_a_pre_tip_snapshot(self):
        competition = {"status": {"type": {"state": "pre"}}, "competitors": [
            {"homeAway": "home", "team": {"id": "1"}},
            {"homeAway": "away", "team": {"id": "2"}},
        ]}
        payload = {"header": {"competitions": [competition]}, "predictor": {
            "homeTeam": {"id": "1", "gameProjection": "41.9"},
            "awayTeam": {"id": "2", "gameProjection": "58.1"},
        }}
        self.assertAlmostEqual(espn_pregame_probability(payload), .419)
        payload["predictor"]["homeTeam"]["id"] = "2"
        self.assertIsNone(espn_pregame_probability(payload))
        payload["predictor"]["homeTeam"]["id"] = "1"
        competition["status"]["type"]["state"] = "in"
        self.assertIsNone(espn_pregame_probability(payload))

    def test_pickcenter_returns_signed_home_spread(self):
        payload = {"header": {"competitions": [{"competitors": [
            {"homeAway": "home", "team": {"id": "1"}},
            {"homeAway": "away", "team": {"id": "2"}},
        ]}]}, "pickcenter": [{"spread": 5.5,
            "homeTeamOdds": {"teamId": "1", "favorite": False},
            "awayTeamOdds": {"teamId": "2", "favorite": True}}]}
        self.assertAlmostEqual(pickcenter_home_spread(payload), -5.5)
        self.assertAlmostEqual(probability_to_elo_edge(.5), 0.)
        competition = payload["header"]["competitions"][0]
        competition.update(date="2026-12-09T00:00Z", status={"type": {"state": "pre"}})
        self.assertEqual(pretip_home_spread(payload, "2026-12-08T23:59:00+00:00"), -5.5)
        self.assertIsNone(pretip_home_spread(payload, "2026-12-09T00:00:00+00:00"))
        competition["status"]["type"]["state"] = "in"
        self.assertIsNone(pretip_home_spread(payload, "2026-12-08T23:59:00+00:00"))

    def test_espn_prior_sets_the_opening_and_fades_by_the_end_of_regulation(self):
        self.assertAlmostEqual(anchored_probability(.518, .518, .419, 2880), .419)
        midway = anchored_probability(.518, .518, .419, 1440)
        self.assertLess(.419, midway)
        self.assertLess(midway, .518)
        self.assertEqual(anchored_probability(.82, .518, .419, 0), .82)
        self.assertEqual(anchored_probability(.82, .518, .419, -100), .82)

    def test_live_scoring_keeps_the_rolling_elo_control_separate(self):
        state = {"game_id": 1, "play_id": "123", "mode": "feed", "model_sha256": "test",
                 "period": 1, "clock": "12:00", "home_score": 0, "away_score": 0}
        forecast_row = {**state, "status": "forecast", "observed_at": "2026-12-08T12:01:00+00:00",
                        "home_probability": .419, "rolling_elo_probability": .518,
                        "preseason_elo_probability": .493, "espn_probability": .428}
        final_row = {**state, "status": "final", "observed_at": "2026-12-08T15:00:00+00:00",
                     "home_score": 100, "away_score": 99}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "forecast.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in (forecast_row, final_row)))
            scores = evaluate_files([path])
        self.assertEqual(scores["espn_prior_vs_rolling"]["rolling_elo"],
                         scores["rolling_vs_preseason"]["rolling_elo"])
        self.assertEqual(scores["espn_prior_vs_rolling"]["espn_prior"], scores["model"])

    def test_rolling_elo_excludes_archived_unfinished_and_same_day_games(self):
        def event(game_id, date, complete=True):
            return {"season": {"year": 2027, "type": 2}, "competitions": [{
                "id": str(game_id), "date": date,
                "status": {"type": {"completed": complete, "name": "STATUS_FINAL"}},
                "competitors": [
                    {"homeAway": "home", "score": "105", "team": {"id": "1"}},
                    {"homeAway": "away", "score": "100", "team": {"id": "2"}},
                ],
            }]}

        with TemporaryDirectory() as temp:
            archive = Path(temp) / "2027"
            archive.mkdir()
            (archive / "coverage.json").write_text(json.dumps({
                "games": 1, "final_elo": {"1": 1500, "2": 1500},
            }))
            pd.DataFrame({"game_id": [1], "game_date": ["2026-12-05"]}).to_parquet(
                archive / "checkpoints.parquet", index=False)
            valid = event(2, "2026-12-07T01:00:00Z")  # December 6 Eastern.
            events = [event(1, "2026-12-06T01:00:00Z"), valid, valid,
                      event(3, "2026-12-07T02:00:00Z", False),
                      event(5, "2026-12-09T00:01:00Z")]
            ratings, meta = freeze_ratings(
                Path(temp), 2027, {"id": "4", "date": "2026-12-09T00:30:00Z"},
                now=datetime(2026, 12, 8, 19, tzinfo=timezone.utc),
                fetch=lambda _: {"events": events},
            )
        shift = 20 * (1 - 1 / (1 + 10 ** (-60 / 400)))
        self.assertAlmostEqual(ratings[1], 1500 + shift)
        self.assertAlmostEqual(ratings[2], 1500 - shift)
        self.assertEqual(meta["ratings_catchup_games"], 1)
        self.assertEqual(meta["ratings_cutoff_date_eastern"], "2026-12-08")

    def test_regulation_stops_possession_at_horn_and_uses_fourth_quarter_inbound(self):
        late_trip = SimpleNamespace(lookup=np.full((20, 41, 2048), 6 * len(DURATIONS) + 12),
                                    elo_slope=0.)
        q4_trip = SimpleNamespace(lookup=np.full((20, 41, 2048), 6 * len(DURATIONS) + 6),
                                  elo_slope=0.)
        simulator = RegulationSimulator([late_trip, late_trip, late_trip, q4_trip])
        states = pd.DataFrame({"clock": [1., 1.], "period": [3, 3], "offense_home": [0, 1],
                               "opening_home": [1, 0], "margin": [-1, 1], "elo_edge": [0., 0.]})
        result = simulator.predict_batch(states, np.zeros((2, 2)), 32, 10)
        self.assertGreater(result[0], 0.98)
        self.assertLess(result[1], 0.02)

    def test_opening_inbound_does_not_guess_team_from_later_jump_ball(self):
        events = pd.DataFrame({"game_id": [1, 2], "game_play_number": [12, 1],
                               "period": [1, 1], "clock": [600., 720.],
                               "type_text": ["Jumpball", "Jump Ball"],
                               "text": ["Away gains possession", "Home gains possession"],
                               "team_id": [5, 3], "home_team_id": [3, 3], "away_team_id": [5, 5]})
        teams, _ = opening_possessions(events)
        self.assertEqual(teams.to_dict(), {2: 1})

    def test_tied_regulation_reaches_a_finished_overtime(self):
        trip = SimpleNamespace(lookup=np.full((20, 41, 2048), 3 * len(DURATIONS) + 6),
                               elo_slope=0.)
        simulator = RegulationSimulator([trip] * 4)
        state = pd.DataFrame({"clock": [1.], "period": [4], "offense_home": [1],
                              "opening_home": [1], "margin": [0], "elo_edge": [0.]})
        forecast = simulator.predict_batch(state, np.zeros((1, 2)), 256, 3)[0]
        self.assertGreater(forecast, 0.35)
        self.assertLess(forecast, 0.65)

    def test_shooting_filter_conditions_on_previous_attempts_only(self):
        shots = pd.DataFrame({"game_id": [10, 10, 11], "shooter": ["1", "1", "1"],
                              "elapsed": [50, 64, 50], "made": [0, 1, 0]})
        baseline = np.full(3, 0.4)
        cold, _ = filter_form(shots, baseline, 0.45, 150)
        shots.loc[0, "made"] = 1
        hot, _ = filter_form(shots, baseline, 0.45, 150)
        self.assertAlmostEqual(cold[0], 0.4)
        self.assertAlmostEqual(hot[0], 0.4)
        self.assertGreater(hot[1], cold[1])
        self.assertAlmostEqual(hot[2], 0.4)

    def test_possession_retains_offensive_rebound_and_transfers_after_make(self):
        plays = pd.DataFrame({
            "game_id": [1, 1, 1, 1], "period": [1, 1, 1, 2],
            "type_text": ["Jump Shot", "Offensive Rebound", "Jump Shot", "Timeout"],
            "team_id": [3, 3, 3, 3], "home_team_id": [3, 3, 3, 3], "away_team_id": [5, 5, 5, 5],
            "shooting_play": [True, False, True, False], "scoring_play": [False, False, True, False],
        })
        result = infer_offense(plays)
        self.assertEqual(result.iloc[:3].tolist(), [3, 3, 5])
        self.assertTrue(pd.isna(result.iloc[3]))

    def test_espn_rejects_same_play_when_score_differs(self):
        raw = {"plays": [{"id": "101", "homeScore": 90, "awayScore": 88, "period": {"number": 4},
                          "clock": {"displayValue": "2:59"}}],
               "winprobability": [{"playId": "101", "homeWinPercentage": 0.69}]}
        rows = pd.DataFrame({"id": ["101"], "game_id": [1], "home_score": [90], "away_score": [88],
                             "period": [4], "clock_display_value": ["2:59"]})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "game.json"
            path.write_text(json.dumps(raw))
            self.assertEqual(match_forecast(path, rows), [{"game_id": 1, "id": "101", "espn": 0.69}])
            rows.loc[0, "home_score"] = 91
            self.assertEqual(match_forecast(path, rows), [])

    def test_same_lead_matters_more_with_less_time(self):
        states = pd.DataFrame({
            "remaining": [360, 60], "margin": [4, 4], "elo_edge": [0, 0],
            "home_team_spread": [2, 2], "game_spread_available": [True, True],
            "offense_home": [1, 1],
        })
        design = features(states, "diffusion_spread")
        self.assertLess(design[0, 0], design[1, 0])
        self.assertGreater(design[0, 1], design[1, 1])

    def test_paired_comparison_weights_games_equally(self):
        games = pd.DataFrame({"game_id": [1, 1, 1, 2], "home_win": [1, 1, 1, 1],
                              "candidate": [0.8, 0.8, 0.8, 0.4], "espn": [0.6] * 4})
        result = bootstrap(games, "candidate", "espn")
        reference = (np.log(0.6 / 0.8) + np.log(0.6 / 0.4)) / 2
        self.assertAlmostEqual(result["delta_log_loss"], reference)

    def test_bayesian_shooting_prior_pools_sparse_players_by_shot_zone(self):
        shots = pd.DataFrame({"shooter": ["1", "2"], "worth": [3, 3], "zone": ["three", "three"]})
        league = pd.DataFrame({"sum": [38.], "size": [96.]}, index=["three"])
        history = pd.DataFrame({"sum": [5.], "size": [10.]},
                               index=pd.MultiIndex.from_tuples([("1", 3, "three")]))
        prior = shooting_prior(shots, league, history)
        self.assertAlmostEqual(prior[0], (5 + 35 * 0.4) / 45)
        self.assertAlmostEqual(prior[1], 0.4)

    def test_observed_sub_out_masks_form_without_looking_at_future_substitutions(self):
        shots = pd.DataFrame({"game_id": [1], "game_play_number": [10], "team_id": [3],
                              "period": [4], "shooter": ["8"], "elapsed": [2700]})
        states = pd.DataFrame({"game_id": [1, 1], "game_play_number": [11, 13],
                               "period": [4, 4], "remaining": [175, 170],
                               "home_team_id": [3, 3], "away_team_id": [5, 5]})
        subs = pd.DataFrame({"game_id": [1], "game_play_number": [12], "period": [4],
                             "team_id": [3], "athlete_id_1": [9], "athlete_id_2": [8]})
        form = substituted_form(states, shots, np.array([0.8]), subs, pd.Series(dtype=float))
        self.assertGreater(form[0, 0], 0)
        self.assertEqual(form[1, 0], 0)

    def test_external_benchmark_checks_clock_score_and_provenance(self):
        frame = pd.DataFrame({
            "game_id": [1], "id": ["play"], "period": [4], "clock_display_value": ["1:03"],
            "home_score": [97], "away_score": [94], "home_win": [1],
            "direct": [0.75], "markov_static": [0.76], "markov_substitutions": [0.80],
        })
        external = frame.assign(home_probability=0.8)
        selection = {"variant": "markov_substitutions", "simulation_weight": 0.5}
        provenance = {"producer": "Test", "model": "fixture", "source": "local fixture"}
        self.assertEqual(compare(frame, selection, external, provenance)["plays"], 1)
        with self.assertRaises(ValueError):
            compare(frame, selection, external.assign(home_score=98), provenance)
        with self.assertRaises(ValueError):
            compare(frame, selection, external, {})

    def test_bayesian_pace_starts_at_league_rate_and_shrinks_small_samples(self):
        rates = posterior_pace(np.array([0, 8, 80]), np.array([0, 60, 600]), 0.10)
        self.assertAlmostEqual(rates[0], 1)
        self.assertGreater(rates[1], 1)
        self.assertLess(rates[1], rates[2])
        self.assertLess(rates[2], 80 / 60)

    def test_feed_replay_sorts_events_and_partitions_the_game_at_the_requested_play(self):
        competition = {"id": "456", "competitors": [
            {"homeAway": "home", "team": {"id": "3"}}, {"homeAway": "away", "team": {"id": "5"}},
        ], "status": {"type": {"completed": True}}}
        payload = {"header": {"season": {"year": 2027}, "competitions": [competition]}, "plays": [
            {"id": "later", "sequenceNumber": "10", "period": {"number": 4},
             "clock": {"displayValue": "0:00"}, "homeScore": 99, "awayScore": 98},
            {"id": "early", "sequenceNumber": "2", "period": {"number": 3},
             "clock": {"displayValue": "0:10.5"}, "homeScore": 70, "awayScore": 74},
        ]}
        prefix = read_plays(payload, "early")
        self.assertEqual(prefix.id.tolist(), ["early"])
        self.assertEqual(prefix.clock.iloc[0], 10.5)
        self.assertEqual(forecast({"season": 2027}, payload, "early")["status"], "awaiting_fourth_quarter")
        self.assertEqual(forecast({"season": 2027}, payload)["home_probability"], 1.)
        with self.assertRaises(ValueError):
            read_plays(payload, "unavailable")

    def test_live_score_keeps_first_prediction_and_excludes_replay_and_postgame(self):
        initial = {"game_id": 456, "play_id": "play", "period": 4, "clock": "1:10",
                   "home_score": 90, "away_score": 87, "status": "forecast", "mode": "feed",
                   "model_sha256": "frozen", "home_probability": 0.7, "espn_probability": None,
                   "observed_at": "2026-12-07T09:05:00+00:00"}
        late_espn = {**initial, "home_probability": 0.8, "espn_probability": 0.75,
                     "observed_at": "2026-12-07T09:05:20+00:00"}
        final = {**initial, "status": "final", "observed_at": "2026-12-07T09:08:00+00:00"}
        post = {**late_espn, "play_id": "post", "observed_at": "2026-12-07T09:09:00+00:00"}
        replay = {**late_espn, "play_id": "replayed", "mode": "replay"}
        matched = matched_forecasts([post, final, replay, late_espn, initial])
        self.assertEqual(matched.play_id.tolist(), ["play"])
        self.assertEqual(matched.home_probability.tolist(), [0.7])
        self.assertEqual(matched.espn_probability.tolist(), [0.75])


if __name__ == "__main__":
    unittest.main()
