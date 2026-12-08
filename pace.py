"""Test a Gamma-Poisson possession-rate update inside the simulator."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from data import infer_offense, load_plays
from evaluate import losses, paired_interval, score
from improve import features
from possession import PossessionModel
from sequence_model import load, shooting_prior, substituted_form, summarize, training_tables
from shooting import filter_form

VALIDATION = (2017, 2018)
TEST = (2021, 2027)
DAMPING = (0., 0.35, 0.7, 1.)


def checkpoint_rates(plays, states):
    team = infer_offense(plays)
    previous = team.groupby([plays.game_id, plays.period]).shift()
    transfer = team.notna() & previous.notna() & team.ne(previous)
    cumulative = transfer.groupby(plays.game_id).cumsum()
    counts = plays[["game_id", "game_play_number"]].assign(count=cumulative)
    merged = states[["game_id", "game_play_number", "remaining"]].merge(
        counts, on=["game_id", "game_play_number"], validate="one_to_one")
    return merged["count"].to_numpy(), 2880 - merged.remaining.to_numpy()


def posterior_pace(count, seconds, historical_rate, prior_seconds=480):
    """Update a Gamma prior for rate from a Poisson count over elapsed time."""
    posterior_rate = (historical_rate * prior_seconds + count) / (prior_seconds + seconds)
    return np.clip(posterior_rate / historical_rate, 0.75, 1.30)


def build(cache, data, year, paths, form):
    years = sorted(int(path.name) for path in cache.iterdir() if path.name.isdigit())
    league, historical, volume, trips, past = training_tables(cache, years, year)
    pace_model = PossessionModel().fit(trips)
    past_counts, past_time = 0., 0.
    for prior_year in (old for old in years if year - 2 <= old < year):
        prior_plays = load_plays(data, prior_year, season_types=(2, 3, 5, 6))
        prior_states = past.loc[past.season.eq(prior_year) & past.target_seconds.eq(180)]
        count, seconds = checkpoint_rates(prior_plays, prior_states)
        past_counts += count.sum()
        past_time += seconds.sum()
    historical_rate = past_counts / past_time
    states = load(cache, year, "checkpoints").reset_index(drop=True)
    shots = load(cache, year, "shots")
    prior = shooting_prior(shots, league, historical)
    _, posterior = filter_form(shots, prior, form["scale"], form["half_life"])
    signals = substituted_form(states, shots, posterior, load(cache, year, "substitutions"),
                               volume, half_life=form["half_life"])
    plays = load_plays(data, year, season_types=(2, 3, 5, 6))
    count, seconds = checkpoint_rates(plays, states)
    pace = posterior_pace(count, seconds, historical_rate)
    # Train the same direct baseline used by the sequence model.
    direct = LogisticRegression(C=0.8, solver="liblinear").fit(features(past, "diffusion_spread"), past.home_win)
    states["direct"] = direct.predict_proba(features(states, "diffusion_spread"))[:, 1]
    always = []
    values = []
    for index, state in enumerate(states.itertuples()):
        seed = int(state.game_id) ^ int(state.target_seconds)
        always.append(pace_model.predict(state, paths=paths, seed=seed))
        home, away = signals[index]
        values.append([pace_model.predict(state, home, away, paths, seed,
                       form_half_life=form["half_life"], pace=pace[index] ** damping if damping else None)
                       for damping in DAMPING])
    states["markov_static"] = always
    states[[f"pace_{damping}" for damping in DAMPING]] = np.array(values)
    return states


def main(args):
    payload = json.loads((args.output / "form_calibration_selection.json").read_text())
    form = payload["selected_form"]
    weight = payload["live_selection"]["simulation_weight"]
    selection = args.output / "pace_selection.json"
    for year in (*VALIDATION, *TEST):
        path = args.output / f"pace_forecasts_{year}_{args.paths}.parquet"
        if not path.exists():
            build(args.cache, args.data, year, args.paths, form).to_parquet(path, index=False)
        print(f"Pace forecasts for {year} saved.", flush=True)
        if year == VALIDATION[-1]:
            development = pd.concat([pd.read_parquet(args.output / f"pace_forecasts_{prior}_{args.paths}.parquet")
                                     for prior in VALIDATION], ignore_index=True)
            candidates = {str(damping): float(losses(development.home_win,
                          (1 - weight) * development.direct + weight * development[f"pace_{damping}"]).mean())
                          for damping in DAMPING}
            chosen = min(candidates, key=candidates.get)
            selection.write_text(json.dumps({"selected": chosen, "validation_log_loss": candidates}, indent=2) + "\n")
        if year in TEST and args.confirm:
            chosen = json.loads(selection.read_text())["selected"]
            states = pd.read_parquet(path)
            report = summarize(states, {"variant": f"pace_{chosen}", "simulation_weight": weight}, args.data)
            states["no_pace"] = (1 - weight) * states.direct + weight * states["pace_0.0"]
            report.update({"year": year, "pace_damping": float(chosen), "selected_on": list(VALIDATION),
                           "no_pace": score(states.home_win, states.no_pace),
                           "pace_increment": paired_interval(states.game_id, states.home_win, states.candidate, states.no_pace)})
            (args.output / f"pace_evaluation_{year}.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path(".data"))
    cli.add_argument("--cache", type=Path, default=Path(".data/archive_v1"))
    cli.add_argument("--output", type=Path, default=Path("results"))
    cli.add_argument("--paths", type=int, default=256)
    cli.add_argument("--confirm", action="store_true")
    main(cli.parse_args())
