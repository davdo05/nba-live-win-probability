"""Isolate the effect of pregame strength inputs on matched NBA forecasts."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from evaluate import paired_interval, score
from improve import features
from regulation import SIMULATION_FIELDS, fit_direct, shooting_forms, train


RESULTS = Path("results")
ARCHIVE = Path(".data/archive_v1")
CACHE = Path(".data/regulation_v1")
YEARS = (2025, 2026, 2027)


def neutral_sites(game_ids):
    neutral = set()
    for game_id in game_ids:
        path = Path(".data/espn") / f"{game_id}.json"
        game = json.loads(path.read_text())["header"]["competitions"][0]
        if game.get("neutralSite"):
            neutral.add(game_id)
    return neutral


def evaluate_inputs(rows, names):
    metrics = {name: score(rows.outcome, rows[name]) for name in names}
    reference = names[0]
    improvements = {name: paired_interval(rows.game_id, rows.outcome, rows[name], rows[reference])
                    for name in names[1:]}
    return {"games": int(rows.game_id.nunique()), "plays": len(rows), "scores": metrics,
            "log_loss_deltas_vs_frozen": improvements}


def run(direct_only):
    market_file = RESULTS / "kalshi_full_1024_archive_matched.csv"
    market = pd.read_csv(market_file, dtype={"play_id": str}).rename(columns={"play_id": "id"})
    gates = ["game_id", "id", "outcome", "kalshi", "espn"]
    assert not market.duplicated(["game_id", "id"]).any()
    output = RESULTS / ("pregame_direct_evaluation.json" if direct_only else "pregame_hybrid_evaluation.json")
    report = {"method": "paired chronological replay; original coefficients, model, and blend weights",
              "neutral_games_excluded": 0, "seasons": {}}
    all_rows = []
    for year in YEARS:
        suffix = "" if year == 2027 else "_kalshi"
        cache_file = RESULTS / f"regulation_forecasts_{year}_1024{suffix}.parquet"
        states = pd.read_parquet(cache_file)
        states["id"] = states.id.astype(str)
        covered = market.loc[market.game_id.isin(states.game_id)]
        neutral = neutral_sites(covered.game_id.unique())
        report["neutral_games_excluded"] += len(neutral)
        if year == 2027:
            fitted = joblib.load(RESULTS / "live_regulation_2027.joblib")
        elif direct_only:
            years = sorted(int(p.name) for p in CACHE.iterdir()
                           if p.name.isdigit() and int(p.name) < year and (p / "coverage.json").exists())
            fitted = {"direct": fit_direct(CACHE, years)}
        else:
            fitted = train(ARCHIVE, CACHE, year)
        ratings_raw = json.loads((CACHE / str(year - 1) / "coverage.json").read_text())["final_elo"]
        ratings = {int(k): v for k, v in ratings_raw.items()}
        home = states.home_team_id.map(ratings).fillna(1500)
        away = states.away_team_id.map(ratings).fillna(1500)
        frozen = states.assign(elo_edge=home - away + 60, game_spread_available=False)
        rolling = states.assign(game_spread_available=False)
        direct = fitted["direct"]
        p_frozen = direct.predict_proba(features(frozen, "diffusion_spread"))[:, 1]
        p_rolling = direct.predict_proba(features(rolling, "diffusion_spread"))[:, 1]
        p_spread = direct.predict_proba(features(states, "diffusion_spread"))[:, 1]
        np.testing.assert_allclose(p_spread, states.direct, atol=1e-12, rtol=1e-10)
        if not direct_only:
            sim_file = RESULTS / f"pregame_frozen_elo_{year}_1024.parquet"
            if sim_file.exists():
                simulated = pd.read_parquet(sim_file)
                assert simulated[["game_id", "id"]].equals(states[["game_id", "id"]])
                p_sim = simulated["frozen_simulation"].to_numpy()
            else:
                all_games = None if year == 2027 else states.game_id.unique()
                forms = shooting_forms(fitted, ARCHIVE, year, states, all_games)
                p_sim = fitted["regulation"].predict(frozen[SIMULATION_FIELDS], forms, 1024)
                simulated = states[["game_id", "id"]].assign(frozen_simulation=p_sim)
                partial = sim_file.with_suffix(".partial")
                simulated.to_parquet(partial, index=False)
                partial.replace(sim_file)
            weight = np.where(states.period.lt(4), .25, .10)
            p_frozen = (1 - weight) * p_frozen + weight * p_sim
            p_rolling = (1 - weight) * p_rolling + weight * states.markov_with_form
            p_spread = (1 - weight) * p_spread + weight * states.markov_with_form
        merged = states.assign(frozen_elo=p_frozen, rolling_elo=p_rolling, archived_spread=p_spread)
        merged = merged.merge(covered[gates], on=["game_id", "id"], validate="one_to_one")
        assert merged.home_win.eq(merged.outcome).all()
        merged = merged.loc[~merged.game_id.isin(neutral)].copy()
        names = ["frozen_elo", "rolling_elo", "archived_spread", "kalshi", "espn"]
        result = evaluate_inputs(merged, names)
        spread_available = merged.game_spread_available & merged.home_team_spread.notna()
        result["games_with_archived_spread"] = int(merged.loc[spread_available, "game_id"].nunique())
        all_rows.append(merged)
        report["seasons"][str(year)] = result
        combined = pd.concat(all_rows, ignore_index=True)
        report["overall"] = evaluate_inputs(combined, names)
        report["fourth_quarter"] = evaluate_inputs(combined.loc[combined.period.eq(4)], names)
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"year": year, **result}, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct-only", action="store_true")
    run(parser.parse_args().direct_only)
