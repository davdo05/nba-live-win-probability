"""Evaluate how much Bayesian shooting form and the Markov simulator add."""
import argparse
import json
from pathlib import Path

import pandas as pd

from evaluate import paired_interval, score
from round2 import fit_models, predict, snapshots

SCORE_DISTRIBUTION_WEIGHT = 0.75
SIMULATOR_WEIGHT = 0.25


def run(data: Path, output: Path):
    # Reuse the prototype's out-of-time forecasts, including its paired
    # simulation runs with identical seeds and with shooting updates disabled.
    fields = {"game_id", "id", "sim_static", "sim_updated", "espn"}
    simulated = pd.read_csv(output / "forecast_snapshots.csv", dtype={"id": str},
                            usecols=fields.__contains__)
    training_a, training_b, evaluation = snapshots(data, (2024, 2025, 2026))
    model = fit_models(pd.concat([training_a, training_b], ignore_index=True))
    direct, distribution = predict(evaluation, model)
    evaluation["score_model"] = (1 - SCORE_DISTRIBUTION_WEIGHT) * direct + SCORE_DISTRIBUTION_WEIGHT * distribution
    forecasts = evaluation.merge(simulated, on=["game_id", "id"], validate="one_to_one")
    for result, simulation in [("markov_blend", "sim_static"), ("bayesian_markov_blend", "sim_updated")]:
        forecasts[result] = (1 - SIMULATOR_WEIGHT) * forecasts.score_model + SIMULATOR_WEIGHT * forecasts[simulation]
    names = ["score_model", "markov_blend", "bayesian_markov_blend"]
    outcome = forecasts.home_win.to_numpy()
    report = {
        "purpose": "Exploratory ablation on the already inspected 2025–26 season",
        "games": int(forecasts.game_id.nunique()),
        "plays": len(forecasts),
        "simulator_weight": SIMULATOR_WEIGHT,
        "scores": {name: score(outcome, forecasts[name]) for name in names},
        "paired": {
            "add_simulator": paired_interval(forecasts.game_id, outcome, forecasts.markov_blend, forecasts.score_model),
            "add_bayesian_filter": paired_interval(forecasts.game_id, outcome, forecasts.bayesian_markov_blend,
                                                   forecasts.markov_blend),
        },
    }
    columns = ["game_id", "id", "game_date", "target_seconds", "home_win", *names]
    if "espn" in forecasts:
        matched = forecasts.dropna(subset=["espn"])
        columns.append("espn")
        report["espn_matched"] = {
            "games": int(matched.game_id.nunique()),
            "plays": len(matched),
            "scores": {name: score(matched.home_win.to_numpy(), matched[name]) for name in [*names, "espn"]},
        }
    (output / "combined_development.json").write_text(json.dumps(report, indent=2) + "\n")
    forecasts[columns].to_csv(output / "combined_development_predictions.csv", index=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path(".data"))
    cli.add_argument("--output", type=Path, default=Path("results"))
    args = cli.parse_args()
    run(args.data, args.output)
