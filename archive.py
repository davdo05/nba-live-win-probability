"""Prepare chronological, per-season NBA modeling data."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from data import extract_shots, infer_offense, load_plays, shot_zones
from possession import extract_trips, take_elo

SEASONS = range(2002, 2028)
COMPETITIONS = (2, 3, 5, 6)
MARKS = (360, 180, 60)


def export(directory, cache):
    cache.mkdir(parents=True, exist_ok=True)
    records, ratings = [], {}
    for season in SEASONS:
        source = directory / f"play_by_play_{season}.parquet"
        if not source.exists():
            continue
        folder = cache / str(season)
        stats = folder / "coverage.json"
        if stats.exists():
            coverage = json.loads(stats.read_text())
            ratings = {int(team): val for team, val in coverage.pop("final_elo").items()}
            records.append(coverage)
            continue
        plays = load_plays(directory, season, season_types=COMPETITIONS)
        elo = take_elo(plays, teams=ratings)
        after = infer_offense(plays)
        plays["offense_home"] = np.where(after.isna(), -1, after.eq(plays.home_team_id))
        fourth = plays.loc[plays.period.eq(4)]
        final = plays.groupby("game_id").tail(1).set_index("game_id").margin
        samples = []
        for checkpoint in MARKS:
            state = fourth.loc[fourth.remaining.ge(checkpoint)].groupby("game_id", sort=False).tail(1)
            state = state.loc[state.remaining.le(checkpoint + 30)].copy()
            state["target_seconds"] = checkpoint
            samples.append(state)
        state = pd.concat(samples, ignore_index=True)
        state["id"] = state.id.astype(str)
        state["elo_edge"] = state.game_id.map(elo)
        state["final_margin"] = state.game_id.map(final)
        spread = pd.read_parquet(source, columns=["id", "home_team_spread", "game_spread_available"])
        spread["id"] = spread.id.astype(str)
        state = state.merge(spread.drop_duplicates("id"), on="id", how="left", validate="many_to_one")
        state["game_spread_available"] = state.game_spread_available.eq(True)
        shots = extract_shots(plays)
        shots["zone"] = shot_zones(shots)
        trips = extract_trips(plays, elo)
        subs = plays.loc[plays.type_text.eq("Substitution"),
                        ["game_id", "game_play_number", "period", "team_id", "athlete_id_1", "athlete_id_2"]]
        folder.mkdir(exist_ok=True)
        state.drop(columns=["text"]).to_parquet(folder / "checkpoints.parquet", index=False)
        trips.to_parquet(folder / "possessions.parquet", index=False)
        shots[["game_id", "game_play_number", "team_id", "period", "shooter", "worth",
               "zone", "made", "elapsed"]].to_parquet(folder / "shots.parquet", index=False)
        subs.to_parquet(folder / "substitutions.parquet", index=False)
        coverage = {"season": season, "games": int(plays.game_id.nunique()), "events": len(plays),
                    "checkpoints": len(state), "shots": len(shots), "possessions": len(trips),
                    "substitution_rows": len(subs)}
        records.append(coverage)
        stats.write_text(json.dumps({**coverage, "final_elo": ratings}) + "\n")
        print(coverage, flush=True)
    (cache / "coverage.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".data"))
    parser.add_argument("--cache", type=Path, default=Path(".data/archive_v1"))
    args = parser.parse_args()
    export(args.data, args.cache)
