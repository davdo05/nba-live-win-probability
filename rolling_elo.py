"""Freeze rolling Elo for a game using completed games from earlier Eastern dates."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
from zoneinfo import ZoneInfo

import pandas as pd

from archive import COMPETITIONS
from espn import fetch_scoreboard
from possession import take_elo


EASTERN = ZoneInfo("America/New_York")


def eastern_date(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(EASTERN).date()


def freeze_ratings(cache, season, competition, now=None, fetch=fetch_scoreboard):
    target = eastern_date(competition["date"])
    today = (now or datetime.now(timezone.utc)).astimezone(EASTERN).date()
    if target > today:
        raise ValueError("Start rolling Elo on the game's Eastern date to include all previous days.")
    archive = cache / str(season)
    try:
        coverage = json.loads((archive / "coverage.json").read_text())
        checkpoints = pd.read_parquet(archive / "checkpoints.parquet", columns=["game_id", "game_date"])
    except FileNotFoundError as error:
        raise ValueError(f"Rolling Elo needs the local season archive at {archive}.") from error
    if checkpoints.game_id.nunique() != coverage["games"] or checkpoints.game_date.isna().any():
        raise ValueError("The Elo archive's game coverage could not be verified.")
    anchor = pd.Timestamp(checkpoints.game_date.max()).date()
    if anchor >= target:
        raise ValueError("This game predates the available Elo snapshot.")
    ratings = {int(team): float(rating) for team, rating in coverage["final_elo"].items()}

    finals = {}
    archived_games = set(checkpoints.game_id.unique())
    day = anchor
    while day < target:
        for event in fetch(day)["events"]:
            if event["season"]["year"] != season or event["season"]["type"] not in COMPETITIONS:
                continue
            game = event["competitions"][0]
            game_id = int(game["id"])
            date = eastern_date(game["date"])
            if date < anchor or date >= target or game_id in archived_games:
                continue
            status = game["status"]["type"]
            if not status.get("completed") or status.get("name") != "STATUS_FINAL":
                continue
            teams = {row["homeAway"]: row for row in game["competitors"]}
            home, away = teams["home"], teams["away"]
            home_score, away_score = int(home["score"]), int(away["score"])
            if home_score == away_score:
                raise ValueError(f"ESPN marked {game['id']} final with a tied score.")
            finals[game_id] = {
                "game_id": game_id, "game_date": date,
                "home_team_id": int(home["team"]["id"]), "away_team_id": int(away["team"]["id"]),
                "home_win": int(home_score > away_score),
            }
        day += timedelta(days=1)
    if finals:
        take_elo(pd.DataFrame(finals.values()), teams=ratings)
    identity = {"ratings": ratings, "archive_through": anchor.isoformat(),
                "cutoff_date_eastern": target.isoformat(), "caught_up_games": sorted(finals)}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return ratings, {"ratings_sha256": digest, "ratings_archive_through": anchor.isoformat(),
                     "ratings_cutoff_date_eastern": target.isoformat(),
                     "ratings_catchup_games": len(finals)}
