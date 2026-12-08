"""Fit and test a conditional Student-t endgame margin forecast."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import t as student
from sklearn.linear_model import Ridge

from espn import match_forecast
from evaluate import paired_interval, score
from improve import features
from regulation import forecast_season, train
from sequence_model import load

DEVELOPMENT = (2017, 2018)
TEST = 2024
MARKOV_WEIGHTS = (0.10, 0.25, 0.50)
DISTRIBUTION_WEIGHTS = (0., 0.25, 0.50, 0.75, 1.)


def horizon(states):
    return np.sqrt(states.remaining.to_numpy() / 60 + 0.12)


def mean_features(states):
    horizon_scale = horizon(states)
    base = features(states, "diffusion_spread")
    free_throws = states.type_text.str.extract(r"(?i)free throw\s*-\s*(\d) of (\d)").astype(float)
    side = np.where(states.team_id.eq(states.home_team_id), 1,
                    np.where(states.team_id.eq(states.away_team_id), -1, 0))
    pending = free_throws[1].sub(free_throws[0]).fillna(0).to_numpy() * side
    return np.column_stack([base, pending / horizon_scale])


def scale_features(states):
    clock = horizon(states)
    margin = np.abs(states.margin.to_numpy()) / clock
    return np.column_stack([np.ones(len(states)), np.log(clock), np.minimum(margin, 8) / 4])


def fit_late(cache, archive, year):
    seasons = sorted(int(path.name) for path in cache.iterdir()
                     if path.name.isdigit() and int(path.name) < year and (path / "coverage.json").exists())
    training = []
    for season in seasons:
        states = load(cache, season, "checkpoints")
        states = states.loc[states.period.eq(4)].copy()
        final = load(archive, season, "checkpoints", ["game_id", "final_margin"]).drop_duplicates("game_id")
        states["final_margin"] = states.game_id.map(final.set_index("game_id").final_margin)
        states["sample_weight"] = 2 ** ((season - year + 1) / 4)
        training.append(states.dropna(subset=["final_margin"]))
    states = pd.concat(training, ignore_index=True)
    weight = states.sample_weight.to_numpy()
    target = (states.final_margin - states.margin).to_numpy() / horizon(states)
    design = mean_features(states)
    mean = Ridge(alpha=15).fit(design, target, sample_weight=weight)
    residual = target - mean.predict(design)
    scale_design = scale_features(states)

    def objective(params):
        scale = np.exp(np.sum(scale_design * params[:3], axis=1))
        degrees = 2 + np.exp(params[3])
        cost = -student.logpdf(residual / scale, degrees) + np.log(scale)
        return float(np.average(cost, weights=weight) + 0.001 * np.sum(params[1:3]**2))

    optimum = minimize(objective, [np.log(np.std(residual)), 0., 0., np.log(10)],
                       bounds=[(-3, 5), (-2, 2), (-2, 2), (-2, 6)], method="L-BFGS-B")
    if not optimum.success or not np.isfinite(optimum.fun):
        raise RuntimeError(f"Endgame distribution did not converge: {optimum.message}")
    return mean, optimum.x


def distribution_probability(states, model):
    mean, params = model
    expected_margin = states.margin.to_numpy() / horizon(states) + mean.predict(mean_features(states))
    scale = np.exp(np.sum(scale_features(states) * params[:3], axis=1))
    return student.cdf(expected_margin / scale, 2 + np.exp(params[3]))


def blend(direct, simulation, distribution, markov_weight, distribution_weight):
    base = (1 - distribution_weight) * direct + distribution_weight * distribution
    return (1 - markov_weight) * base + markov_weight * simulation


def run(args):
    manifest = args.output / "endgame_selection.json"
    candidates = []
    years = DEVELOPMENT if args.stage == "develop" else (TEST,)
    selection = json.loads(manifest.read_text()) if args.stage == "confirm" else None
    if selection is not None and args.paths != selection["paths"]:
        raise ValueError("Development and confirmation must use the same number of paths.")
    if args.stage == "develop" and manifest.exists():
        raise ValueError("Selection is frozen. Use a new output directory for another round.")
    for year in years:
        base = args.output / f"regulation_forecasts_{year}_{args.paths}.parquet"
        if base.exists():
            rows = pd.read_parquet(base)
            states = rows.loc[rows.period.eq(4)].copy()
        else:
            model = train(args.archive, args.cache, year)
            states = forecast_season(model, args.archive, args.cache, year, args.paths, periods=(4,))
        states["distribution"] = distribution_probability(states, fit_late(args.cache, args.archive, year))
        candidates.append(states)
        print(f"Chronological endgame forecasts ready for {year}.", flush=True)
    rows = pd.concat(candidates, ignore_index=True)
    if selection is None:
        trials = []
        for markov in MARKOV_WEIGHTS:
            for distribution in DISTRIBUTION_WEIGHTS:
                result = blend(rows.direct, rows.markov_with_form, rows.distribution, markov, distribution)
                trials.append({"markov_weight": markov, "distribution_weight": distribution,
                               **score(rows.home_win, result)})
        trials.sort(key=lambda trial: trial["log_loss"])
        manifest.write_text(json.dumps({"selected": trials[0], "trials": trials,
                                        "years": list(DEVELOPMENT), "paths": args.paths}, indent=2) + "\n")
        print(json.dumps(trials[0]), flush=True)
        return

    chosen = selection["selected"]
    distribution_trial = next(trial for trial in selection["trials"] if trial["distribution_weight"] > 0)
    rows["candidate"] = blend(rows.direct, rows.markov_with_form, rows.distribution,
                              chosen["markov_weight"], chosen["distribution_weight"])
    rows["without_form"] = blend(rows.direct, rows.markov_static, rows.distribution,
                                 chosen["markov_weight"], chosen["distribution_weight"])
    rows["previous"] = blend(rows.direct, rows.markov_with_form, rows.distribution, 0.10, 0.)
    rows["with_student_t"] = blend(rows.direct, rows.markov_with_form, rows.distribution,
                                   distribution_trial["markov_weight"],
                                   distribution_trial["distribution_weight"])
    matches = []
    for game, group in rows.groupby("game_id"):
        path = args.data / "espn" / f"{game}.json"
        if path.exists():
            matches.extend(match_forecast(path, group))
    if not matches:
        raise ValueError("No exactly matched ESPN games are available.")
    paired = rows.merge(pd.DataFrame(matches), on=["game_id", "id"], validate="one_to_one")
    names = ["candidate", "previous", "without_form", "with_student_t", "espn"]
    report = {
        "year": TEST, "selected": chosen, "paths": args.paths,
        "student_t_trial": distribution_trial,
        "games": int(paired.game_id.nunique()), "plays": len(paired),
        "scores": {name: score(paired.home_win, paired[name]) for name in names},
        "paired": {name: paired_interval(paired.game_id, paired.home_win, paired.candidate, paired[name])
                   for name in names if name != "candidate"},
        "student_t_vs_previous": paired_interval(paired.game_id, paired.home_win,
                                                  paired.with_student_t, paired.previous),
    }
    (args.output / "endgame_confirmation.json").write_text(json.dumps(report, indent=2) + "\n")
    paired[["game_id", "id", "period", "clock_display_value", "home_score", "away_score", "home_win", *names]
           ].to_parquet(args.output / "endgame_matched_forecasts.parquet", index=False)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["develop", "confirm"])
    parser.add_argument("--data", type=Path, default=Path(".data"))
    parser.add_argument("--archive", type=Path, default=Path(".data/archive_v1"))
    parser.add_argument("--cache", type=Path, default=Path(".data/regulation_v1"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--paths", type=int, default=256)
    options = parser.parse_args()
    if options.paths < 1:
        parser.error("--paths must be positive.")
    options.output.mkdir(exist_ok=True, parents=True)
    run(options)
