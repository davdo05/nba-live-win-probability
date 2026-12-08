"""Prepare phase-dependent transition and benchmark data from the NBA archive."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from archive import COMPETITIONS, SEASONS
from data import infer_offense, load_plays
from possession import extract_trips, take_elo

MARKS = {1: (540, 180), 2: (540, 180), 3: (540, 180), 4: (360, 180, 60)}


def opening_possessions(plays):
    opening = plays.loc[plays.period.eq(1) & plays.clock.ge(719)
                        & plays.type_text.fillna("").str.contains(r"jump\s*ball", case=False)
                        & plays.text.fillna("").str.contains("gains possession", case=False)]
    opening = opening.loc[opening.team_id.eq(opening.home_team_id) | opening.team_id.eq(opening.away_team_id)]
    first = opening.drop_duplicates("game_id").set_index("game_id")
    return first.team_id.eq(first.home_team_id).astype(int), first.game_play_number


def checkpoints(plays, elo):
    after = infer_offense(plays)
    plays = plays.assign(offense_home=np.where(after.isna(), -1, after.eq(plays.home_team_id)))
    tip_home, tip_event = opening_possessions(plays)
    states = []
    for period, marks in MARKS.items():
        quarter = plays.loc[plays.period.eq(period)]
        for clock in marks:
            samples = quarter.loc[quarter.clock.between(clock, clock + 30)]
            state = samples.groupby("game_id", sort=False).tail(1).copy()
            state["target_seconds"] = clock
            states.append(state)
    state = pd.concat(states, ignore_index=True)
    state["id"] = state.id.astype(str)
    state["elo_edge"] = state.game_id.map(elo)
    tip_visible = state.game_play_number.ge(state.game_id.map(tip_event))
    state["opening_home"] = state.game_id.map(tip_home).where(tip_visible).fillna(-1).astype(int)
    return state


def prepare(directory, cache):
    cache.mkdir(parents=True, exist_ok=True)
    ratings, audit = {}, []
    for season in SEASONS:
        existing = cache / str(season) / "coverage.json"
        source = directory / f"play_by_play_{season}.parquet"
        if existing.exists():
            coverage = json.loads(existing.read_text())
            ratings = {int(team): rate for team, rate in coverage.pop("final_elo").items()}
            audit.append(coverage)
            continue
        if not source.exists():
            continue
        plays = load_plays(directory, season, season_types=COMPETITIONS)
        elo = take_elo(plays, teams=ratings)
        states = checkpoints(plays, elo)
        spreads = pd.read_parquet(source, columns=["id", "home_team_spread", "game_spread_available"])
        spreads["id"] = spreads.id.astype(str)
        states = states.merge(spreads.drop_duplicates("id"), on="id", how="left", validate="many_to_one")
        states["game_spread_available"] = states.game_spread_available.eq(True)
        trips = extract_trips(plays, elo, periods=(1, 2, 3, 4))
        folder = existing.parent
        folder.mkdir(exist_ok=True)
        states.drop(columns=["text"]).to_parquet(folder / "checkpoints.parquet", index=False)
        trips.to_parquet(folder / "possessions.parquet", index=False)
        coverage = {"season": season, "games": int(plays.game_id.nunique()), "plays": len(plays),
                    "checkpoints": len(states), "possessions": len(trips),
                    "confirmed_opening_tips": int(states.loc[states.opening_home.ge(0)].game_id.nunique())}
        existing.write_text(json.dumps({**coverage, "final_elo": ratings}) + "\n")
        audit.append(coverage)
        print(json.dumps(coverage), flush=True)
    (cache / "coverage.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path(".data"))
    cli.add_argument("--cache", type=Path, default=Path(".data/regulation_v1"))
    args = cli.parse_args()
    prepare(args.data, args.cache)
