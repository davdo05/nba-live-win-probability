"""Retrospective replication with a learned score-distribution model."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import t as student
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss

from data import load_plays
from espn import match_forecast
from evaluate import losses
from improve import bootstrap, features, prepare
from possession import take_elo

YEARS = (2020, 2021, 2022, 2023)
ALPHA = 0.0125
BLEND_WEIGHTS = (0., 0.25, 0.5, 0.75, 1.)


def horizon(table):
    return np.sqrt(table.remaining.to_numpy() / 60 + 0.12)


def mean_features(table):
    design = features(table, "diffusion_situational").copy()
    design[:, 0] = np.clip(design[:, 0], -15, 15)
    return design


def spread_features(table):
    length = horizon(table)
    gap = np.abs(table.margin.to_numpy()) / length
    return np.column_stack([np.ones(len(table)), np.log(length), np.minimum(gap, 8) / 4])


def fit_models(table):
    direct = LogisticRegression(C=0.8, solver="liblinear").fit(
        features(table, "diffusion_situational"), table.home_win)
    time_scale = horizon(table)
    target = (table.final_margin - table.margin).to_numpy() / time_scale
    mean = Ridge(alpha=18).fit(mean_features(table), target)
    residual = target - mean.predict(mean_features(table))
    covariates = spread_features(table)

    def nll(parameters):
        scale = np.exp(covariates @ parameters[:3])
        degrees = 2 + np.exp(parameters[3])
        return float((-student.logpdf(residual / scale, degrees) + np.log(scale)).mean()
                     + 0.001 * np.sum(parameters[1:3] ** 2))

    fitted = minimize(nll, [np.log(np.std(residual)), 0., 0., np.log(10.)],
                      bounds=[(-3, 5), (-2, 2), (-2, 2), (-2, 6)], method="L-BFGS-B")
    if not fitted.success or not np.isfinite(fitted.fun):
        raise RuntimeError(f"Score distribution fit failed: {fitted.message}")
    return direct, mean, fitted.x


def predict(table, fitted):
    direct, mean, parameters = fitted
    direct_probability = direct.predict_proba(features(table, "diffusion_situational"))[:, 1]
    final_center = table.margin.to_numpy() / horizon(table) + mean.predict(mean_features(table))
    scale = np.exp(spread_features(table) @ parameters[:3])
    score_probability = student.cdf(final_center / scale, 2 + np.exp(parameters[3]))
    return direct_probability, score_probability


def snapshots(directory, years):
    seasons = [load_plays(directory, year) for year in years]
    elo = take_elo(pd.concat(seasons, ignore_index=True))
    result = []
    for year, season in zip(years, seasons):
        frame = prepare(directory, year, elo, season)
        # Sparse historical feeds occasionally span two landmarks with one event.
        frame = frame.loc[frame.remaining.sub(frame.target_seconds).between(0, 30)].copy()
        final_margin = season.groupby("game_id").tail(1).set_index("game_id").margin
        frame["final_margin"] = frame.game_id.map(final_margin)
        result.append(frame)
    return result


def develop(directory, output):
    retrain = snapshots(directory, YEARS[:3])
    historical = pd.concat(retrain[:2], ignore_index=True)
    validation = retrain[2]
    direct, distribution = predict(validation, fit_models(historical))
    metrics = {weight: float(losses(validation.home_win, (1 - weight) * direct + weight * distribution).mean())
               for weight in BLEND_WEIGHTS}
    weight = min(metrics, key=metrics.get)
    models = fit_models(pd.concat(retrain, ignore_index=True))
    artifact = output / "round2_model.joblib"
    joblib.dump((weight, models), artifact)
    manifest = {"score_distribution_weight": weight, "validation_log_loss": metrics,
                "validation_season": 2022, "confirmation_season": 2023, "nominal_alpha": ALPHA,
                "freeze_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest()}
    (output / "round2_development.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


def confirm(directory, output):
    artifact = output / "round2_model.joblib"
    manifest = json.loads((output / "round2_development.json").read_text())
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != manifest["freeze_sha256"]:
        raise ValueError("The frozen model does not match its development manifest.")
    match_inputs = snapshots(directory, YEARS)[-1]
    weight, models = joblib.load(artifact)
    direct, distribution = predict(match_inputs, models)
    match_inputs["candidate"] = (1 - weight) * direct + weight * distribution
    matches = []
    for game_id, rows in match_inputs.groupby("game_id"):
        path = directory / "espn" / f"{game_id}.json"
        if path.exists():
            matches.extend(match_forecast(path, rows))
    if not matches:
        raise ValueError("No exact ESPN play matches were found.")
    matched = match_inputs.merge(pd.DataFrame(matches), on=["game_id", "id"], validate="one_to_one")
    paired = bootstrap(matched, "candidate", "espn", alpha=ALPHA)
    report = {"candidate": "regularized logistic and Student-t score model",
              "score_distribution_weight": weight, "nominal_alpha": ALPHA,
              "games": int(matched.game_id.nunique()), "plays": len(matched),
              "potential_games": int(match_inputs.game_id.nunique()),
              "first_game": str(matched.game_date.min()), "last_game": str(matched.game_date.max()),
              "freeze_sha256": manifest["freeze_sha256"],
              "scores": {name: {"log_loss": float(losses(matched.home_win, matched[name]).mean()),
                                "brier": float(brier_score_loss(matched.home_win, matched[name]))}
                         for name in ["candidate", "espn"]},
              "paired": paired, "beats_espn": paired["interval_sequential"][1] < 0}
    (output / "round2_confirmation.json").write_text(json.dumps(report, indent=2) + "\n")
    matched[["game_id", "id", "game_date", "target_seconds", "clock_display_value",
             "home_score", "away_score", "home_win", "candidate", "espn"]].to_csv(
                 output / "round2_matched_predictions.csv", index=False)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["develop", "confirm"])
    parser.add_argument("--data", type=Path, default=Path(".data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "round2_confirmation.json").exists():
        parser.error("Round 2 is already scored. Use a fresh holdout for the next round.")
    if args.stage == "develop" and (args.output / "round2_development.json").exists():
        parser.error("Round 2 is already frozen.")
    action = develop if args.stage == "develop" else confirm
    action(args.data, args.output)
