"""Freeze and serve the Bayesian semi-Markov model from successive ESPN events."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
from http.client import HTTPException
import json
from pathlib import Path
import time
from urllib.parse import quote
from urllib.request import urlopen

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from data import extract_shots, infer_offense, shot_zones
from espn import fetch_summary
from improve import features
from possession import PossessionModel
from pregame_prior import anchored_probability, espn_pregame_probability, recorded_prior
from regulation_archive import opening_possessions
from rolling_elo import freeze_ratings
from sequence_model import FORM_HALF_LIFE, FORM_SCALE, shooting_prior, substituted_form, training_tables
from shooting import filter_form


def train(cache, season, output):
    years = sorted(int(path.name) for path in cache.iterdir()
                   if path.name.isdigit() and (path / "coverage.json").exists()
                   and int(path.name) < season)
    if not years:
        raise ValueError("No completed season archive precedes the requested season.")
    league, players, volume, trips, historical = training_tables(cache, years, season)
    direct = LogisticRegression(C=0.8, solver="liblinear").fit(
        features(historical, "diffusion_spread"), historical.home_win)
    coverage = json.loads((cache / str(years[-1]) / "coverage.json").read_text())
    model = {
        "season": season, "training_years": years, "league": league, "players": players,
        "volume": volume, "direct": direct, "simulator": PossessionModel().fit(trips),
        "ratings": {int(key): rating for key, rating in coverage["final_elo"].items()},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output)
    return {"season": season, "training_years": years, "model": str(output)}


def read_plays(payload, through=None):
    competition = payload["header"]["competitions"][0]
    teams = {row["homeAway"]: int(row["team"]["id"]) for row in competition["competitors"]}
    game_id = int(competition["id"])
    if not payload.get("plays"):
        return pd.DataFrame()
    ordered = sorted(payload["plays"], key=lambda play: int(play["sequenceNumber"]))
    rows = []
    for play in ordered:
        clock = play.get("clock", {}).get("displayValue")
        period = play.get("period", {}).get("number")
        if clock is None or not period or play.get("homeScore") is None or play.get("awayScore") is None:
            if through == str(play["id"]):
                raise ValueError(f"Play {through} has an incomplete game state.")
            continue
        minutes, seconds = str(clock).split(":") if ":" in str(clock) else ("0", clock)
        seconds = float(minutes) * 60 + float(seconds)
        athlete_ids = [player.get("athlete", {}).get("id") for player in play.get("participants", [])]
        home_score, away_score = int(play["homeScore"]), int(play["awayScore"])
        rows.append({
            "id": str(play["id"]), "game_id": game_id, "game_play_number": int(play["sequenceNumber"]),
            "period": period, "clock_display_value": str(clock), "clock": seconds,
            "remaining": seconds + 720 * max(0, 4 - period),
            "home_score": home_score, "away_score": away_score, "margin": home_score - away_score,
            "home_team_id": teams["home"], "away_team_id": teams["away"],
            "team_id": int(play.get("team", {}).get("id", 0)),
            "athlete_id_1": float(athlete_ids[0]) if athlete_ids and athlete_ids[0] else np.nan,
            "athlete_id_2": float(athlete_ids[1]) if len(athlete_ids) > 1 and athlete_ids[1] else np.nan,
            "type_text": play.get("type", {}).get("text", ""), "text": play.get("text", ""),
            "shooting_play": bool(play.get("shootingPlay")), "scoring_play": bool(play.get("scoringPlay")),
            "score_value": play.get("scoreValue", 0), "points_attempted": play.get("pointsAttempted", np.nan),
        })
        if through == str(play["id"]):
            break
    if through is not None and (not rows or rows[-1]["id"] != through):
        raise ValueError(f"Play {through} was absent from the feed.")
    return pd.DataFrame(rows)


def forecast(model, payload, through=None, spread=None, paths=4096, elo_edge_override=None):
    plays = read_plays(payload, through)
    if plays.empty:
        return {"status": "awaiting_play"}
    state = plays.tail(1).copy()
    current = state.iloc[0]
    year = payload["header"].get("season", {}).get("year")
    if year is not None and int(year) != model["season"]:
        raise ValueError(f"The bundle is frozen for {model['season']}, but the game is from {year}.")
    info = {
        "game_id": int(current.game_id), "play_id": str(current.id), "period": int(current.period),
        "clock": str(current.clock_display_value), "home_score": int(current.home_score),
        "away_score": int(current.away_score),
    }
    competition = payload["header"]["competitions"][0]
    complete = competition.get("status", {}).get("type", {}).get("completed", False)
    if complete and through is None:
        return {**info, "status": "final", "home_probability": float(current.margin > 0)}
    if current.period < 4 and "regulation" not in model:
        return {**info, "status": "awaiting_fourth_quarter"}
    if current.clock <= 0 and current.period >= 4:
        return {**info, "status": "awaiting_confirmed_result_or_overtime"}
    offense = infer_offense(plays).iloc[-1]
    state["offense_home"] = -1 if pd.isna(offense) else int(offense == current.home_team_id)
    ratings = model["ratings"]
    home_bonus = 0 if competition.get("neutralSite") else 60
    state["elo_edge"] = (ratings.get(current.home_team_id, 1500.) - ratings.get(current.away_team_id, 1500.) + home_bonus
                          if elo_edge_override is None else elo_edge_override)
    # Spread is optional and must be supplied as a pre-tip home advantage in points.
    state["home_team_spread"] = np.nan if spread is None else spread
    state["game_spread_available"] = spread is not None
    direct = model["direct"].predict_proba(features(state, "diffusion_spread"))[0, 1]
    shots = extract_shots(plays)
    forms = (0., 0.)
    if not shots.empty:
        shots["zone"] = shot_zones(shots)
        prior = shooting_prior(shots, model["league"], model["players"])
        _, posterior = filter_form(shots, prior, FORM_SCALE, FORM_HALF_LIFE)
        subs = plays[plays.type_text.eq("Substitution")]
        forms = substituted_form(state, shots, posterior, subs, model["volume"])[0]
    seed = int(current.game_id) ^ int(current.game_play_number)
    if "regulation" in model:
        opening, _ = opening_possessions(plays)
        state["opening_home"] = opening.get(current.game_id, -1)
        simulated = model["regulation"].predict_batch(state, np.asarray([forms]), paths, seed)[0]
        phase = "early" if current.period < 4 else "late"
        weight = model["regulation_weights"][phase]["weight"]
    else:
        simulated = model["simulator"].predict(next(state.itertuples()), *forms, paths=paths, seed=seed,
                                               form_half_life=FORM_HALF_LIFE)
        weight = 0.5
    if "phase_calibrators" in model:
        calibrator = model["phase_calibrators"].get(int(current.period))
        if calibrator is not None:
            clipped = np.clip([direct, simulated], 1e-5, 1 - 1e-5)
            logits = np.log(clipped / (1 - clipped)).reshape(1, -1)
            home_probability = float(calibrator.predict_proba(logits)[0, 1])
        else:
            home_probability = float((1 - weight) * direct + weight * simulated)
    else:
        home_probability = float((1 - weight) * direct + weight * simulated)
    probabilities = {str(item["playId"]): item.get("homeWinPercentage")
                     for item in payload.get("winprobability", [])}
    return {**info, "status": "forecast", "home_probability": home_probability,
            "game_state_probability": float(direct), "simulation_probability": float(simulated),
            "home_form": float(forms[0]), "away_form": float(forms[1]),
            "espn_probability": probabilities.get(info["play_id"]), "paths": paths}


def market_quote(ticker):
    endpoint = "https://external-api.kalshi.com/trade-api/v2/markets/" + quote(ticker, safe="")
    with urlopen(endpoint, timeout=6) as response:
        market = json.load(response)["market"]
    bid, ask = (float(market[key]) for key in ("yes_bid_dollars", "yes_ask_dollars"))
    if market["ticker"] != ticker or market["status"] != "active" or not 0 <= bid <= ask <= 1:
        return {}
    return {"kalshi_probability": (bid + ask) / 2, "kalshi_bid": bid, "kalshi_ask": ask,
            "kalshi_ticker": ticker}


def pickcenter_home_spread(payload):
    """Return the signed home spread from an ESPN pickcenter quote."""
    competition = payload["header"]["competitions"][0]
    teams = {row["homeAway"]: str(row["team"]["id"]) for row in competition["competitors"]}
    for quote in payload.get("pickcenter", []):
        try:
            spread = abs(float(quote["spread"]))
            if not np.isfinite(spread):
                continue
            home = quote["homeTeamOdds"]
            away = quote["awayTeamOdds"]
            if str(home["teamId"]) != teams["home"] or str(away["teamId"]) != teams["away"]:
                continue
            if bool(home.get("favorite")) == bool(away.get("favorite")):
                continue
            return spread if home.get("favorite") else -spread
        except (KeyError, TypeError, ValueError):
            continue
    return None


def probability_to_elo_edge(probability):
    probability = float(np.clip(probability, 1e-5, 1 - 1e-5))
    return 400.0 * np.log10(probability / (1 - probability))


def pretip_home_spread(payload, observed_at):
    competition = payload["header"]["competitions"][0]
    if competition.get("status", {}).get("type", {}).get("state") != "pre" or payload.get("plays"):
        return None
    tip = competition.get("date")
    if tip is None or datetime.fromisoformat(observed_at) >= datetime.fromisoformat(tip.replace("Z", "+00:00")):
        return None
    return pickcenter_home_spread(payload)


def apply_pregame_prior(model, payload, result, prior, opening_probability, paths):
    probability, observed_at = prior
    metadata = {"pregame_home_probability": probability, "pregame_observed_at": observed_at,
                "pregame_source": "espn_matchup_predictor"}
    if result["status"] == "awaiting_play":
        competition = payload["header"]["competitions"][0]
        if competition.get("status", {}).get("type", {}).get("state") == "pre":
            result = {**result, **metadata, "status": "pregame", "game_id": int(competition["id"]),
                      "home_probability": probability}
        return result, opening_probability
    if result["status"] != "forecast":
        return result, opening_probability

    if opening_probability is None:
        opening_play = next((play for play in payload.get("plays", [])
                             if play.get("period", {}).get("number") == 1
                             and play.get("clock", {}).get("displayValue") == "12:00"
                             and play.get("homeScore") == play.get("awayScore") == 0), None)
        if opening_play is None:
            return result, opening_probability
        if str(opening_play["id"]) == result["play_id"]:
            opening_probability = result["home_probability"]
        else:
            opening = forecast(model, payload, through=str(opening_play["id"]), paths=paths)
            if opening["status"] != "forecast":
                return result, opening_probability
            opening_probability = opening["home_probability"]

    minutes, _, seconds = result["clock"].rpartition(":")
    remaining = float(minutes or 0) * 60 + float(seconds) + 720 * (4 - result["period"])
    original = result["home_probability"]
    adjusted = anchored_probability(original, opening_probability, probability, remaining)
    return {**result, **metadata, "rolling_elo_probability": original,
            "home_probability": adjusted}, opening_probability


def serve(args):
    model = joblib.load(args.model)
    preseason = model.copy() if args.rolling_elo else None
    fingerprint = hashlib.sha256(args.model.read_bytes()).hexdigest()
    source = args.summary
    previous = None
    rating_info = None
    feed_digest = None
    prior = None
    frozen_spread = None
    use_spread = args.spread_anchor or args.shadow_spread
    opening_probability = None
    while True:
        try:
            payload = json.loads(source.read_text()) if source else fetch_summary(args.game_id)
            received = datetime.now(timezone.utc).isoformat()
            if args.feed_log:
                raw = json.dumps(payload, separators=(",", ":")).encode()
                digest = hashlib.sha256(raw).digest()
                if digest != feed_digest:
                    with gzip.open(args.feed_log, "ab") as capture:
                        capture.write(b'{"observed_at":"' + received.encode() + b'","summary":' + raw + b'}\n')
                    feed_digest = digest
            if rating_info is None:
                if args.rolling_elo:
                    competition = payload["header"]["competitions"][0]
                    season = payload["header"].get("season", {}).get("year", model["season"])
                    if int(season) != model["season"]:
                        raise ValueError("The rolling ratings and model must match the game's season.")
                    ratings, metadata = freeze_ratings(args.ratings_archive, model["season"], competition)
                    model["ratings"] = ratings
                    rating_info = {"rating_mode": "rolling_elo", **metadata}
                else:
                    rating_info = {"rating_mode": "preseason"}
                if args.espn_pregame_prior:
                    competition = payload["header"]["competitions"][0]
                    prior = recorded_prior(args.feed_log, competition["id"])
                if use_spread:
                    competition = payload["header"]["competitions"][0]
                    frozen_spread = recorded_prior(args.feed_log, competition["id"], pretip_home_spread)
            if use_spread:
                spread = pretip_home_spread(payload, received)
                if spread is not None:
                    frozen_spread = spread, received
        except (OSError, HTTPException, json.JSONDecodeError) as error:
            if not args.watch:
                raise
            print(json.dumps({"status": "feed_retry", "error": str(error)}), flush=True)
        else:
            result = forecast(model, payload, args.through, args.pregame_home_advantage, args.paths)
            if preseason is not None and result["status"] == "forecast":
                baseline = forecast(preseason, payload, args.through, args.pregame_home_advantage, args.paths)
                result["preseason_elo_probability"] = baseline["home_probability"]
            if args.espn_pregame_prior:
                projection = espn_pregame_probability(payload)
                if projection is not None and (prior is None or prior[0] != projection):
                    prior = projection, received
                if prior is not None:
                    result, opening_probability = apply_pregame_prior(
                        model, payload, result, prior, opening_probability, args.paths)
            if use_spread and frozen_spread is not None and result["status"] == "forecast":
                spread_weight = 1.0 if args.spread_anchor else args.shadow_spread_weight
                if spread_weight == 1 or prior is not None:
                    spread, spread_seen = frozen_spread
                    spread_edge = spread / 1.1 * 50.0
                    combined_edge = spread_edge
                    if spread_weight < 1:
                        combined_edge = ((1 - spread_weight) * probability_to_elo_edge(prior[0])
                                         + spread_weight * spread_edge)
                    combined_spread = combined_edge / 50.0 * 1.1
                    shadow = forecast(model, payload, args.through, combined_spread, args.paths,
                                      elo_edge_override=combined_edge)
                    result.update({"spread_shadow_probability": shadow["home_probability"],
                                   "spread_shadow_spread": spread,
                                   "spread_shadow_edge": combined_edge,
                                   "spread_shadow_weight": spread_weight,
                                   "spread_shadow_source": "espn_pickcenter",
                                   "spread_shadow_observed_at": spread_seen})
                    if args.spread_anchor:
                        result["fallback_home_probability"] = result["home_probability"]
                        result["home_probability"] = shadow["home_probability"]
                        result["forecast_variant"] = "pretip_spread"
            market_time = None
            if args.kalshi_ticker and result["status"] in {"pregame", "forecast"}:
                try:
                    prices = market_quote(args.kalshi_ticker)
                except (OSError, HTTPException, ValueError, TypeError, KeyError):
                    prices = {}
                if prices:
                    result.update(prices)
                    market_time = datetime.now(timezone.utc).isoformat()
            if result != previous:
                result_with_time = {**result, **rating_info, "espn_received_at": received,
                                    "observed_at": datetime.now(timezone.utc).isoformat(),
                                    "model_sha256": fingerprint, "mode": "replay" if source or args.through else "feed"}
                if market_time:
                    result_with_time["kalshi_observed_at"] = market_time
                line = json.dumps(result_with_time, allow_nan=False)
                print(line, flush=True)
                if args.log:
                    with args.log.open("a") as file:
                        file.write(line + "\n")
                previous = result
            if not args.watch or result["status"] == "final":
                return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--cache", type=Path, default=Path(".data/archive_v1"))
    fit.add_argument("--season", type=int, required=True)
    fit.add_argument("--model", type=Path, required=True)
    live = sub.add_parser("forecast")
    live.add_argument("--model", type=Path, required=True)
    inputs = live.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--game-id", type=int)
    inputs.add_argument("--summary", type=Path)
    live.add_argument("--through")
    live.add_argument("--pregame-home-advantage", type=float)
    live.add_argument("--paths", type=int, default=4096)
    live.add_argument("--rolling-elo", action="store_true", help="Freeze updated Elo using earlier completed games.")
    live.add_argument("--espn-pregame-prior", action="store_true",
                      help="Anchor the live model to ESPN's Matchup Predictor captured before tipoff.")
    live.add_argument("--shadow-spread", action="store_true",
                      help="Log a BPI-plus-spread possession candidate without replacing the main forecast.")
    live.add_argument("--spread-anchor", action="store_true",
                      help="Use a captured pre-tip spread as the main live forecast when available.")
    live.add_argument("--shadow-spread-weight", type=float, default=1.0,
                      help="Weight on the signed pre-tip spread in the shadow strength edge.")
    local_ratings = Path(".data/regulation_v1")
    live.add_argument("--ratings-archive", type=Path,
                      default=local_ratings if local_ratings.is_dir() else Path("data/ratings"))
    live.add_argument("--watch", action="store_true")
    live.add_argument("--poll-seconds", type=int, default=20)
    live.add_argument("--log", type=Path)
    live.add_argument("--feed-log", type=Path, help="Append changed ESPN snapshots to a gzip JSONL file.")
    live.add_argument("--kalshi-ticker", help="Public Kalshi home-team win contract.")
    args = parser.parse_args()
    if args.command == "train":
        print(json.dumps(train(args.cache, args.season, args.model)))
    else:
        if not 0 <= args.shadow_spread_weight <= 1:
            parser.error("--shadow-spread-weight must be between 0 and 1.")
        if args.espn_pregame_prior and (not args.rolling_elo or args.pregame_home_advantage is not None):
            parser.error("--espn-pregame-prior requires --rolling-elo and its default Elo strength input.")
        if args.paths < 1 or args.poll_seconds < 15 or (args.watch and (args.through or args.summary)):
            parser.error("Use positive paths, polling of at least 15 seconds, and a game ID for watch mode.")
        serve(args)
