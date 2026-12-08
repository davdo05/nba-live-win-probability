"""Bayesian player form and phase-specific semi-Markov simulation for every quarter."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from espn import match_forecast
from evaluate import losses, paired_interval, score
from improve import features
from possession import PossessionModel, RegulationSimulator
from sequence_model import load, shooting_prior, substituted_form, training_tables
from shooting import filter_form

DEVELOPMENT = (2017, 2018)
TEST = (2022, 2027)
WEIGHTS = (0.10, 0.25, 0.50, 0.75, 1.0)
FORM_SCALE = 0.30
HALF_LIFE = 360
SIMULATION_FIELDS = ["game_id", "id", "period", "clock", "margin", "elo_edge",
                     "opening_home", "offense_home"]


def train(archive, cache, season):
    years = sorted(int(path.name) for path in cache.iterdir()
                   if path.name.isdigit() and (path / "coverage.json").exists() and int(path.name) < season)
    if not years:
        raise ValueError("No eligible archive seasons precede the requested season.")
    league, history, volume, _, _ = training_tables(archive, years, season)
    direct = fit_direct(cache, years)
    # Read one phase at a time to bound memory across the full archive.
    models = []
    for period in range(1, 5):
        historical = []
        for year in years:
            path = cache / str(year) / "possessions.parquet"
            trips = pd.read_parquet(path, filters=[("period", "==", period)])
            trips["sample_weight"] = 2 ** ((year - season + 1) / 4)
            historical.append(trips)
        models.append(PossessionModel().fit(pd.concat(historical, ignore_index=True)))
    elo = json.loads((cache / str(years[-1]) / "coverage.json").read_text())["final_elo"]
    return {"season": season, "training_years": years, "league": league, "players": history,
            "volume": volume, "direct": direct, "regulation": RegulationSimulator(models),
            "ratings": {int(key): value for key, value in elo.items()}}


def fit_direct(cache, years):
    states = pd.concat([load(cache, year, "checkpoints") for year in years], ignore_index=True)
    return LogisticRegression(C=0.8, solver="liblinear").fit(
        features(states, "diffusion_spread"), states.home_win)


def shooting_forms(model, archive, year, states, game_ids=None):
    shots = load(archive, year, "shots")
    substitutions = load(archive, year, "substitutions")
    if game_ids is not None:
        shots = shots.loc[shots.game_id.isin(game_ids)].reset_index(drop=True)
        substitutions = substitutions.loc[substitutions.game_id.isin(game_ids)]
    prior = shooting_prior(shots, model["league"], model["players"])
    _, posterior = filter_form(shots, prior, FORM_SCALE, HALF_LIFE)
    return substituted_form(states, shots, posterior, substitutions,
                            model["volume"], half_life=HALF_LIFE)


def forecast_season(model, archive, cache, year, paths, periods=(1, 2, 3, 4), game_ids=None):
    states = load(cache, year, "checkpoints")
    states = states.loc[states.period.isin(periods)]
    if game_ids is not None:
        states = states.loc[states.game_id.isin(game_ids)]
    states = states.sort_values(["game_id", "game_play_number"]).reset_index(drop=True)
    forms = shooting_forms(model, archive, year, states, game_ids)
    states["direct"] = model["direct"].predict_proba(features(states, "diffusion_spread"))[:, 1]
    fields = states[SIMULATION_FIELDS]
    simulator = model["regulation"]
    states["markov_with_form"] = simulator.predict(fields, forms, paths)
    states["markov_static"] = simulator.predict(fields, np.zeros_like(forms), paths)
    return states


def fit_weights(validation):
    result = {}
    for name, states in [("early", validation[validation.period.lt(4)]), ("late", validation[validation.period.eq(4)])]:
        trials = {}
        for weight in WEIGHTS:
            p = (1 - weight) * states.direct + weight * states.markov_with_form
            trials[weight] = float(losses(states.home_win, p).mean())
        result[name] = {"weight": min(trials, key=trials.get), "validation_log_loss": trials}
    return result


def evaluate(states, weights, data):
    phase = np.where(states.period.lt(4), weights["early"]["weight"], weights["late"]["weight"])
    states["hybrid"] = (1 - phase) * states.direct + phase * states.markov_with_form
    states["without_form"] = (1 - phase) * states.direct + phase * states.markov_static
    outcome = states.home_win
    base = {
        "scores": {model: score(outcome, states[model]) for model in ["hybrid", "without_form", "direct"]},
        "form_difference": paired_interval(states.game_id, outcome, states.hybrid, states.without_form),
    }
    matches = []
    for game_id, subset in states.groupby("game_id"):
        path = data / "espn" / f"{game_id}.json"
        if path.exists():
            matches.extend(match_forecast(path, subset))
    if not matches:
        return base
    matched = states.merge(pd.DataFrame(matches), on=["game_id", "id"], validate="one_to_one")
    groups = [("all", matched), ("early", matched[matched.period.lt(4)])]
    groups.extend((f"quarter_{quarter}", matched[matched.period.eq(quarter)]) for quarter in range(1, 5))
    for label, group in groups:
        if group.empty:
            continue
        base[label] = {
            "games": int(group.game_id.nunique()), "plays": len(group),
            "scores": {name: score(group.home_win, group[name])
                       for name in ["hybrid", "without_form", "direct", "espn"]},
            "difference": paired_interval(group.game_id, group.home_win, group.hybrid, group.espn),
        }
    return base


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "regulation_selection.json"
    if args.stage == "serve-bundle":
        bundle = train(args.archive, args.cache, args.year)
        bundle["regulation_weights"] = json.loads(manifest.read_text())["horizons"]
        file = args.output / f"live_regulation_{args.year}.joblib"
        joblib.dump(bundle, file)
        print(f"Frozen bundle saved to {file}", flush=True)
        return

    frozen = None
    if args.stage == "confirm":
        frozen = json.loads(manifest.read_text())
        if frozen["paths"] != args.paths:
            raise ValueError("Confirmation must use the same path count as development.")
    elif manifest.exists():
        raise ValueError("Development is frozen. Use a new output directory for another round.")
    years = DEVELOPMENT if args.stage == "develop" else TEST
    all_states = []
    for year in years:
        file = args.output / f"regulation_forecasts_{year}_{args.paths}.parquet"
        if file.exists():
            frame = pd.read_parquet(file)
        else:
            frame = forecast_season(train(args.archive, args.cache, year), args.archive, args.cache, year, args.paths)
            frame.to_parquet(file, index=False)
        if frozen is not None:
            results = evaluate(frame, frozen["horizons"], args.data)
            results.update({"year": year, "scope": "fresh full-game benchmark" if year == TEST[0]
                            else "previously inspected season", "games": int(frame.game_id.nunique()),
                            "plays": len(frame), "paths": args.paths, "selection": frozen})
            (args.output / f"regulation_evaluation_{year}.json").write_text(json.dumps(results, indent=2) + "\n")
            print(json.dumps(results), flush=True)
        else:
            all_states.append(frame)
            print(f"Development forecasts for {year} ready.", flush=True)
    if args.stage == "develop":
        weights = fit_weights(pd.concat(all_states, ignore_index=True))
        configuration = {"years": list(DEVELOPMENT), "paths": args.paths, "horizons": weights,
                         "form_scale": FORM_SCALE, "form_half_life": HALF_LIFE}
        manifest.write_text(json.dumps(configuration, indent=2) + "\n")
        print(json.dumps(configuration), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["develop", "confirm", "serve-bundle"])
    parser.add_argument("--data", type=Path, default=Path(".data"))
    parser.add_argument("--archive", type=Path, default=Path(".data/archive_v1"))
    parser.add_argument("--cache", type=Path, default=Path(".data/regulation_v1"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--paths", type=int, default=256)
    parser.add_argument("--year", type=int, default=2027)
    args = parser.parse_args()
    if args.paths < 1:
        parser.error("--paths must be positive.")
    run(args)
