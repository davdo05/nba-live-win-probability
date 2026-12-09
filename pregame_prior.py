"""Anchor the live model to ESPN's published pre-tip Matchup Predictor."""
import gzip
import json
import math


def espn_pregame_probability(payload):
    competition = payload["header"]["competitions"][0]
    if competition.get("status", {}).get("type", {}).get("state") != "pre" or payload.get("plays"):
        return None
    teams = {row["homeAway"]: str(row["team"]["id"]) for row in competition["competitors"]}
    predictor = payload.get("predictor") or {}
    try:
        home, away = (predictor[key] for key in ("homeTeam", "awayTeam"))
        if str(home["id"]) != teams["home"] or str(away["id"]) != teams["away"]:
            return None
        home_pct, away_pct = float(home["gameProjection"]), float(away["gameProjection"])
    except (KeyError, TypeError, ValueError):
        return None
    if 0 < home_pct < 100 and 0 < away_pct < 100 and abs(home_pct + away_pct - 100) <= 0.2:
        return home_pct / 100
    return None


def recorded_prior(path, game_id, read_value=None):
    """Recover the last valid pre-tip observation after a watcher restart."""
    prior = None
    if path is None or not path.exists():
        return prior
    try:
        with gzip.open(path, "rt") as archive:
            for line in archive:
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                payload = row["summary"]
                competition = payload["header"]["competitions"][0]
                if str(competition["id"]) != str(game_id):
                    continue
                if competition.get("status", {}).get("type", {}).get("state") != "pre":
                    break
                value = (read_value(payload, row["observed_at"]) if read_value is not None
                         else espn_pregame_probability(payload))
                if value is not None and (read_value is not None or prior is None or prior[0] != value):
                    prior = value, row["observed_at"]
    except (EOFError, gzip.BadGzipFile):
        # An interrupted gzip member can follow complete pregame captures.
        pass
    return prior


def anchored_probability(live_probability, opening_probability, prior_probability, regulation_remaining):
    weight = min(1.0, max(0.0, regulation_remaining / 2880))
    if weight == 0:
        return live_probability

    def log_odds(probability):
        probability = min(1 - 1e-6, max(1e-6, probability))
        return math.log(probability / (1 - probability))

    offset = log_odds(prior_probability) - log_odds(opening_probability)
    return 1 / (1 + math.exp(-log_odds(live_probability) - weight * offset))
