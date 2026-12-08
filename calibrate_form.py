"""Learn how strongly to update shooting form before evaluating another season."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import losses
from sequence_model import load, season_forecasts, shooting_prior, summarize, training_tables
from shooting import filter_form

TUNING = (2017, 2018)
TESTS = (2020, 2027)
CONFIGURATIONS = tuple((scale, half_life) for half_life in (120, 360) for scale in (0., 0.05, 0.10, 0.20, 0.30)
                       if scale > 0 or half_life == 120)


def select(cache, years):
    results = {config: [] for config in CONFIGURATIONS}
    for year in TUNING:
        league, history, _, _, _ = training_tables(cache, years, year)
        shots = load(cache, year, "shots")
        baseline = shooting_prior(shots, league, history)
        outcome = shots.made.to_numpy()
        for config in CONFIGURATIONS:
            prediction, _ = filter_form(shots, baseline, *config)
            results[config].append(float(losses(outcome, prediction).mean()))
    return sorted([{"scale": scale, "half_life": half_life, "mean_log_loss": float(np.mean(metrics)),
                    "season_log_loss": metrics}
                   for (scale, half_life), metrics in results.items()], key=lambda row: row["mean_log_loss"])


def run(directory, cache, output, paths, stage):
    years = sorted(int(path.name) for path in cache.iterdir() if path.name.isdigit()
                   and (path / "coverage.json").exists())
    manifest = output / "form_calibration_selection.json"
    if stage == "develop":
        if manifest.exists():
            raise ValueError("Form calibration has already been frozen.")
        results = select(cache, years)
        chosen = next(row for row in results if row["scale"] > 0)
        selection = json.loads((output / "sequence_selection.json").read_text())[0]
        payload = {"selected_form": chosen, "shot_model_candidates": results,
                   "selection_years": list(TUNING), "live_selection": selection}
        manifest.write_text(json.dumps(payload, indent=2) + "\n")
        print(json.dumps(payload), flush=True)
        return
    payload = json.loads(manifest.read_text())
    form = payload["selected_form"]
    for year in TESTS:
        forecast_file = output / f"form_calibrated_forecasts_{year}.parquet"
        shot_file = forecast_file.with_suffix(".json")
        result = output / f"form_calibrated_evaluation_{year}.json"
        if result.exists():
            continue
        if forecast_file.exists() and shot_file.exists():
            states = pd.read_parquet(forecast_file)
            analysis = json.loads(shot_file.read_text())
        else:
            states, analysis = season_forecasts(cache, years, year, paths, form["scale"], form["half_life"])
            states.to_parquet(forecast_file, index=False)
            shot_file.write_text(json.dumps(analysis, indent=2) + "\n")
        if stage == "forecast":
            print(f"Forecasts for {year} saved before comparison.", flush=True)
            continue
        report = summarize(states, payload["live_selection"], directory)
        report.update({"year": year, "shooting": analysis, "filter_parameters": form,
                       "paths_per_state": paths, "selected_on": list(TUNING),
                       "benchmark_scope": "new to this evaluation" if year == 2020 else "previously inspected season"})
        result.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["develop", "forecast", "confirm"])
    parser.add_argument("--data", type=Path, default=Path(".data"))
    parser.add_argument("--cache", type=Path, default=Path(".data/archive_v1"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--paths", type=int, default=512)
    args = parser.parse_args()
    run(args.data, args.cache, args.output, args.paths, args.stage)
