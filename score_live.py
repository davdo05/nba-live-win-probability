"""Evaluate forecasts captured prospectively by live.py for completed games."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import pandas as pd

from evaluate import paired_interval, score

PLAY_STATE = ["game_id", "play_id", "period", "clock", "home_score", "away_score"]


def matched_forecasts(records):
    ordered = sorted((row for row in records if row.get("mode") == "feed"),
                     key=lambda row: datetime.fromisoformat(row["observed_at"]))
    closed = {}
    for index, row in enumerate(ordered):
        if row.get("status") == "final" and row["home_score"] != row["away_score"]:
            closed.setdefault(row["game_id"], (index, int(row["home_score"] > row["away_score"])))
    samples = []
    for index, row in enumerate(ordered):
        if row.get("status") != "forecast":
            continue
        final = closed.get(row["game_id"])
        if final is None or index >= final[0]:
            continue
        samples.append({**row, "outcome": final[1]})
    if not samples:
        raise ValueError("No completed games with forecasts recorded before the final result.")
    forecasts = pd.DataFrame(samples)
    fingerprints = forecasts["model_sha256"].drop_duplicates()
    if len(fingerprints) != 1 or fingerprints.isna().any():
        raise ValueError("Each comparison must use the same frozen model bundle.")
    # Capture our first prediction for a state, then use the first ESPN value
    # observed for that exact state before the game was declared final.
    first = forecasts.drop_duplicates(PLAY_STATE).drop(columns="espn_probability")
    espn = forecasts.dropna(subset=["espn_probability"]).drop_duplicates(PLAY_STATE)
    return first.merge(espn[PLAY_STATE + ["espn_probability"]], on=PLAY_STATE, validate="one_to_one")


def evaluate_files(files):
    records = []
    for path in files:
        with path.open() as file:
            records.extend(json.loads(line) for line in file if line.strip())
    matched = matched_forecasts(records)
    if matched.empty:
        raise ValueError("None of the recorded forecasts has an ESPN match before the final result.")
    result = {
        "model_sha256": matched.model_sha256.iat[0],
        "games": int(matched.game_id.nunique()),
        "plays": len(matched),
        "model": score(matched.outcome, matched.home_probability),
        "espn": score(matched.outcome, matched.espn_probability),
        "paired": paired_interval(matched.game_id, matched.outcome, matched.home_probability,
                                  matched.espn_probability),
    }
    rolling = matched.get("rolling_elo_probability", matched.home_probability).fillna(matched.home_probability)
    if "rolling_elo_probability" in matched:
        paired = matched.dropna(subset=["rolling_elo_probability"])
        if not paired.empty:
            result["espn_prior_vs_rolling"] = {
                "games": int(paired.game_id.nunique()),
                "plays": len(paired),
                "espn_prior": score(paired.outcome, paired.home_probability),
                "rolling_elo": score(paired.outcome, paired.rolling_elo_probability),
                "paired": paired_interval(paired.game_id, paired.outcome, paired.home_probability,
                                          paired.rolling_elo_probability),
            }
    if "preseason_elo_probability" in matched:
        paired = matched.assign(rolling=rolling).dropna(subset=["preseason_elo_probability"])
        if not paired.empty:
            result["rolling_vs_preseason"] = {
                "plays": len(paired),
                "rolling_elo": score(paired.outcome, paired["rolling"]),
                "preseason_elo": score(paired.outcome, paired.preseason_elo_probability),
                "paired": paired_interval(paired.game_id, paired.outcome, paired["rolling"],
                                          paired.preseason_elo_probability),
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(evaluate_files(args.logs), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result)
    print(result, end="")
