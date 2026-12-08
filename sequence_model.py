"""Bayesian shooter updates drive a semi-Markov simulation of future possessions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from espn import match_forecast
from evaluate import losses, paired_interval, score, team_form
from improve import features
from possession import PossessionModel
from shooting import filter_form

VALIDATION = (2017, 2018)
CONFIRMATION = 2019
MODERN = (2023, 2024, 2025, 2026, 2027)
ESPN_ARCHIVES = (CONFIRMATION, 2023, 2026, 2027)
WEIGHTS = (0.1, 0.25, 0.5, 1.)
FORM_SCALE = 0.30
FORM_HALF_LIFE = 360


def load(cache, year, table, columns=None):
    return pd.read_parquet(cache / str(year) / f"{table}.parquet", columns=columns)


def training_tables(cache, years, year):
    marginal, joint, volume, trip_samples, states = [], [], [], [], []
    for old in years:
        if old >= year:
            break
        historical = load(cache, old, "shots", ["shooter", "worth", "zone", "made"])
        weight = 2 ** ((old - year + 1) / 4)
        for keys, target in [(["zone"], marginal), (["shooter", "worth", "zone"], joint)]:
            summary = historical.groupby(keys).made.agg(["sum", "size"]) * weight
            target.append(summary)
        volume.append(historical.groupby("shooter").size().mul(weight))
        sample = load(cache, old, "possessions")
        sample["sample_weight"] = weight
        trip_samples.append(sample)
        states.append(load(cache, old, "checkpoints"))
    return (pd.concat(marginal).groupby(level=0).sum(), pd.concat(joint).groupby(level=[0, 1, 2]).sum(),
            pd.concat(volume).groupby(level=0).sum(), pd.concat(trip_samples), pd.concat(states))


def shooting_prior(shots, league, records):
    zone = shots.zone.map((league["sum"] + 2) / (league["size"] + 4)).fillna(0.45)
    keys = pd.MultiIndex.from_frame(shots[["shooter", "worth", "zone"]])
    history = records.reindex(keys).fillna(0)
    return (history["sum"].to_numpy() + 35 * zone.to_numpy()) / (history["size"].to_numpy() + 35)


def substituted_form(states, shots, posterior, substitutions, volume, half_life=FORM_HALF_LIFE):
    """Weight last known form by likely shot share, masking observed sub-outs."""
    shot_games = {key: game for key, game in shots.assign(form=posterior).groupby("game_id", sort=False)}
    sub_games = dict(tuple(substitutions.groupby("game_id", sort=False)))
    player_volume = volume.to_dict()
    result = []
    for state in states.itertuples():
        game = shot_games.get(state.game_id)
        if game is None:
            result.append((0., 0.))
            continue
        played = game[game.game_play_number.le(state.game_play_number)]
        subs = sub_games.get(state.game_id)
        if subs is not None:
            subs = subs[(subs.game_play_number.le(state.game_play_number)) & subs.period.eq(state.period)]
        period_end = 2880 + 300 * max(0, state.period - 4)
        now = period_end - state.remaining
        forms = []
        for team_id in (state.home_team_id, state.away_team_id):
            attempts = played[played.team_id.eq(team_id)]
            latest = attempts.drop_duplicates("shooter", keep="last").set_index("shooter")
            seen = {name: (int(row.game_play_number), True) for name, row in latest.iterrows()
                    if row.period == state.period}
            if subs is not None:
                for row in subs[subs.team_id.eq(team_id)].itertuples():
                    for player, active in ((row.athlete_id_1, True), (row.athlete_id_2, False)):
                        if pd.isna(player) or player <= 0:
                            continue
                        key = str(int(player))
                        if row.game_play_number >= seen.get(key, (-1, True))[0]:
                            seen[key] = (row.game_play_number, active)
            recent = attempts.tail(22).shooter.value_counts().to_dict()
            active = sorted((name for name in seen if seen[name][1]),
                            key=lambda player: seen[player][0], reverse=True)[:5]
            backup = [name for name in reversed(latest.index)
                      if name not in active and seen.get(name, (0, True))[1]]
            active.extend(backup[:5 - len(active)])
            weights = [0.5 + recent.get(name, 0) + min(5, np.sqrt(player_volume.get(name, 0)) / 10)
                       for name in active]
            signal = []
            for name in active:
                if name not in latest.index:
                    signal.append(0.)
                    continue
                last = latest.loc[name]
                signal.append(last.form * np.exp2(-max(0, now - last.elapsed) / half_life))
            forms.append(float(np.dot(signal, weights) / (sum(weights) + 1)) if weights else 0.)
        result.append(forms)
    return np.array(result)


def season_forecasts(cache, years, year, paths, form_scale=FORM_SCALE, half_life=FORM_HALF_LIFE):
    league, history, volume, trips, training = training_tables(cache, years, year)
    states = load(cache, year, "checkpoints").reset_index(drop=True)
    shots = load(cache, year, "shots")
    subs = load(cache, year, "substitutions")
    prior = shooting_prior(shots, league, history)
    updated, form = filter_form(shots, prior, form_scale, half_life)
    availability = substituted_form(states, shots, form, subs, volume, half_life=half_life)
    recent = team_form(states, shots, form)
    direct = LogisticRegression(C=0.8, solver="liblinear").fit(
        features(training, "diffusion_spread"), training.home_win)
    states["direct"] = direct.predict_proba(features(states, "diffusion_spread"))[:, 1]
    model = PossessionModel().fit(trips)
    result = []
    for index, state in enumerate(states.itertuples()):
        seed = int(state.game_id) ^ int(state.target_seconds)
        predictions = []
        for home, away in [(0., 0.), recent[index], availability[index]]:
            predictions.append(model.predict(state, home, away, paths, seed, form_half_life=half_life))
        result.append(predictions)
    states[["markov_static", "markov_recent", "markov_substitutions"]] = np.array(result)
    analysis = {"attempts": len(shots), "static": score(shots.made.to_numpy(), prior),
                "bayesian": score(shots.made.to_numpy(), updated),
                "substitution_signal_nonzero": int(np.any(availability, axis=1).sum())}
    return states, analysis


def rank(validation):
    results = []
    for simulation in ["markov_recent", "markov_substitutions"]:
        for weight in WEIGHTS:
            estimate = (1 - weight) * validation.direct + weight * validation[simulation]
            results.append({"variant": simulation, "simulation_weight": weight,
                            "log_loss": float(losses(validation.home_win, estimate).mean())})
    return sorted(results, key=lambda trial: trial["log_loss"])


def summarize(states, chosen, directory=None):
    variant = chosen["variant"]
    weight = chosen["simulation_weight"]
    states["candidate"] = (1 - weight) * states.direct + weight * states[variant]
    states["no_bayesian"] = (1 - weight) * states.direct + weight * states.markov_static
    models = ["candidate", "no_bayesian", "direct"]
    report = {"games": int(states.game_id.nunique()), "plays": len(states),
              "scores": {name: score(states.home_win, states[name]) for name in models},
              "bayesian_increment": paired_interval(states.game_id, states.home_win, states.candidate, states.no_bayesian)}
    if directory is not None:
        matches = []
        for game_id, subset in states.groupby("game_id"):
            path = directory / "espn" / f"{game_id}.json"
            if path.exists():
                matches.extend(match_forecast(path, subset))
        if matches:
            matched = states.merge(pd.DataFrame(matches), on=["game_id", "id"], validate="one_to_one")
            report["espn"] = {"games": int(matched.game_id.nunique()), "plays": len(matched),
                              "scores": {name: score(matched.home_win, matched[name]) for name in [*models, "espn"]},
                              "difference": paired_interval(matched.game_id, matched.home_win, matched.candidate, matched.espn)}
    return report


def run(directory, cache, output, paths):
    years = sorted(int(path.name) for path in cache.iterdir() if path.name.isdigit()
                   and (path / "coverage.json").exists())
    output.mkdir(parents=True, exist_ok=True)
    stages = {}
    for year in (*VALIDATION, CONFIRMATION, *MODERN):
        if year not in years:
            raise ValueError(f"{year} is missing. Run archive.py first.")
        path = output / f"sequence_forecasts_{year}_{paths}.parquet"
        metadata = path.with_suffix(".json")
        if path.exists() and metadata.exists():
            states, detail = pd.read_parquet(path), json.loads(metadata.read_text())
        else:
            states, detail = season_forecasts(cache, years, year, paths)
            states.to_parquet(path, index=False)
            metadata.write_text(json.dumps(detail, indent=2) + "\n")
        stages[year] = states, detail

        if year == VALIDATION[-1]:
            development = pd.concat([stages[point][0] for point in VALIDATION], ignore_index=True)
            candidates = rank(development)
            chosen = candidates[0]
            (output / "sequence_selection.json").write_text(json.dumps(candidates, indent=2) + "\n")
        if year >= CONFIRMATION:
            report = summarize(states, chosen, directory if year in ESPN_ARCHIVES else None)
            report.update({"year": year, "selected_on": list(VALIDATION), "selection": chosen,
                           "shooting": detail, "paths_per_state": paths})
            (output / f"sequence_evaluation_{year}.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report), flush=True)
        else:
            print(f"Development season {year} complete.", flush=True)
    combined = pd.concat([stages[year][0] for year in ESPN_ARCHIVES], ignore_index=True)
    aggregate = summarize(combined, chosen, directory)
    aggregate.update({"years": list(ESPN_ARCHIVES),
                      "scope": "Retrospective aggregation across available matched ESPN archives."})
    (output / "sequence_aggregate.json").write_text(json.dumps(aggregate, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path(".data"))
    cli.add_argument("--cache", type=Path, default=Path(".data/archive_v1"))
    cli.add_argument("--output", type=Path, default=Path("results"))
    cli.add_argument("--paths", type=int, default=512)
    args = cli.parse_args()
    run(args.data, args.cache, args.output, args.paths)
