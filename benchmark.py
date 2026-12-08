"""Score externally supplied forecasts on identical game states."""
import argparse
import json
from pathlib import Path

import pandas as pd

from evaluate import paired_interval, score
from sequence_model import summarize

STATE = ["game_id", "id", "period", "clock_display_value", "home_score", "away_score"]


def compare(forecasts, selection, external, provenance):
    if not provenance.get("producer") or not provenance.get("source") or not provenance.get("model"):
        raise ValueError("Identify the forecast producer, model, and source.")
    summarize(forecasts, selection)
    if not external.home_probability.between(0, 1).all():
        raise ValueError("All external forecasts must be between 0 and 1.")
    matched = forecasts.merge(external[STATE + ["home_probability"]], on=STATE, validate="one_to_one")
    if matched.empty:
        raise ValueError("No forecasts matched the exact play, period, clock and score.")
    return {
        "external_forecast": provenance,
        "games": int(matched.game_id.nunique()),
        "plays": len(matched),
        "candidate": score(matched.home_win, matched.candidate),
        "external": score(matched.home_win, matched.home_probability),
        "paired": paired_interval(matched.game_id, matched.home_win, matched.candidate, matched.home_probability),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("forecast_parquet", type=Path)
    cli.add_argument("selection_json", type=Path)
    cli.add_argument("external_csv", type=Path)
    cli.add_argument("external_provenance_json", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    selection = json.loads(args.selection_json.read_text())
    external = pd.read_csv(args.external_csv, dtype={"id": str, "clock_display_value": str})
    forecasts = pd.read_parquet(args.forecast_parquet)
    provenance = json.loads(args.external_provenance_json.read_text())
    report = compare(forecasts, selection[0], external, provenance)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
