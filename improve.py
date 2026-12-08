"""Develop independent probability forecasts, then score a frozen candidate."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from data import load_plays
from espn import match_forecast
from evaluate import losses, make_snapshots
from possession import take_elo

YEARS = (2024, 2025, 2026, 2027)
ALPHA = 0.025
TRIALS = ("diffusion_elo", "diffusion_spread", "diffusion_recent", "diffusion_situational")


def features(table, variant):
    leftover = table.remaining.to_numpy()
    horizon = np.sqrt(leftover / 60 + 0.12)
    normalized_lead = table.margin.to_numpy() / horizon
    elo = table.elo_edge.to_numpy() / 50
    spread = table.home_team_spread.where(table.game_spread_available).to_numpy()
    spread = np.where(np.isfinite(spread), spread, 1.1 * elo)
    possession = table.offense_home.map({-1: 0, 0: -1, 1: 1}).to_numpy()
    strength = elo if variant == "diffusion_elo" else spread
    result = [normalized_lead, strength * horizon / 5, possession / horizon,
              normalized_lead / horizon]
    if variant in ("diffusion_recent", "diffusion_situational"):
        result.append(table.recent_margin_change.to_numpy() / 10)
    if variant == "diffusion_situational":
        result.extend([table.recent_turnover_edge / 2, table.recent_rebound_edge / 2,
                       table.recent_three_edge / 2, table.timeout_edge / 3,
                       table.pending_free_throws / horizon])
    return np.column_stack(result)


def add_context(states, plays):
    """Only use event information through the scored action."""
    games = {key: rows for key, rows in plays.groupby("game_id", sort=False)}
    context = []
    for row in states.itertuples():
        preceding = games[row.game_id]
        preceding = preceding[preceding.game_play_number.le(row.game_play_number)]
        types = preceding.type_text.fillna("").str.lower()
        team = np.where(preceding.team_id.eq(row.home_team_id), 1,
                        np.where(preceding.team_id.eq(row.away_team_id), -1, 0))
        recent = preceding.period.eq(row.period) & preceding.remaining.le(row.remaining + 90)
        timeout = types.str.contains("timeout", regex=False)
        turnover = types.str.contains("turnover", regex=False)
        rebound = types.str.contains("offensive rebound", regex=False)
        threes = preceding.shooting_play & preceding.score_value.eq(3)
        free_throws = types.str.extract(r"free throw\s*-\s*(\d) of (\d)").dropna()
        pending = 0
        if len(free_throws):
            last_ft = free_throws.iloc[-1]
            if free_throws.index[-1] == preceding.index[-1]:
                pending = (int(last_ft.iloc[1]) - int(last_ft.iloc[0])) * team[-1]
        context.append((-team[recent & turnover].sum(), team[recent & rebound].sum(),
                        team[recent & threes].sum(), -team[timeout].sum(), pending))
    fields = ["recent_turnover_edge", "recent_rebound_edge", "recent_three_edge",
              "timeout_edge", "pending_free_throws"]
    states[fields] = np.array(context)
    return states


def prepare(directory, year, elo, plays):
    cache = directory / f"round1_features_{year}.csv"
    if cache.exists():
        return pd.read_csv(cache, dtype={"id": str, "clock_display_value": str})
    lines = pd.read_parquet(directory / f"play_by_play_{year}.parquet",
                            columns=["id", "home_team_spread", "game_spread_available"])
    lines["id"] = lines.id.astype(str)
    snapshots = make_snapshots(plays, elo).merge(lines, on="id", validate="many_to_one")
    snapshots = add_context(snapshots, plays)
    snapshots.to_csv(cache, index=False)
    return snapshots


def bootstrap(frame, candidate, reference, alpha=ALPHA):
    difference = losses(frame.home_win, frame[candidate]) - losses(frame.home_win, frame[reference])
    group = difference.groupby(frame.game_id).mean().to_numpy()
    rng = np.random.default_rng(123)
    samples = np.concatenate([rng.choice(group, (1000, len(group))).mean(axis=1) for _ in range(20)])
    return {"delta_log_loss": float(group.mean()),
            "interval_95": np.quantile(samples, [0.025, 0.975]).tolist(),
            "interval_sequential": np.quantile(samples, [alpha / 2, 1 - alpha / 2]).tolist()}


def train(directory, output):
    seasons = [load_plays(directory, year) for year in YEARS[:3]]
    elo = take_elo(pd.concat(seasons, ignore_index=True))
    samples = [prepare(directory, year, elo, plays) for year, plays in zip(YEARS, seasons)]
    fit = pd.concat(samples[:2], ignore_index=True)
    validation = samples[2]
    diagnostics = {}
    for name in TRIALS:
        model = LogisticRegression(C=0.8, solver="liblinear")
        model.fit(features(fit, name), fit.home_win)
        forecast = model.predict_proba(features(validation, name))[:, 1]
        diagnostics[name] = float(losses(validation.home_win, forecast).mean())
    chosen = min(diagnostics, key=diagnostics.get)
    all_development = pd.concat(samples, ignore_index=True)
    model = LogisticRegression(C=0.8, solver="liblinear")
    model.fit(features(all_development, chosen), all_development.home_win)
    artifact = output / "round1_model.joblib"
    joblib.dump((chosen, model), artifact)
    result = {"validation_season": 2026, "validation_log_loss": diagnostics,
              "selected": chosen, "freeze_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
              "confirmation_season": 2027, "nominal_alpha": ALPHA}
    (output / "round1_development.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def confirm(directory, output):
    artifact = output / "round1_model.joblib"
    manifest = json.loads((output / "round1_development.json").read_text())
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != manifest["freeze_sha256"]:
        raise ValueError("The frozen model does not match its development manifest.")
    chosen, model = joblib.load(artifact)
    seasons = [load_plays(directory, year) for year in YEARS]
    elo = take_elo(pd.concat(seasons, ignore_index=True))
    test = prepare(directory, YEARS[-1], elo, seasons[-1])
    test["candidate"] = model.predict_proba(features(test, chosen))[:, 1]
    matches = []
    for game_id, rows in test.groupby("game_id"):
        path = directory / "espn" / f"{game_id}.json"
        if path.exists():
            matches.extend(match_forecast(path, rows))
    if not matches:
        raise ValueError("No exact ESPN play matches were found.")
    matched = test.merge(pd.DataFrame(matches), on=["game_id", "id"], validate="one_to_one")
    report = {"candidate": chosen, "first_game": str(matched.game_date.min()),
              "last_game": str(matched.game_date.max()), "games": int(matched.game_id.nunique()),
              "plays": len(matched), "potential_games": int(test.game_id.nunique()),
              "freeze_sha256": manifest["freeze_sha256"],
              "scores": {name: {"log_loss": float(losses(matched.home_win, matched[name]).mean()),
                                "brier": float(brier_score_loss(matched.home_win, matched[name]))}
                         for name in ["candidate", "espn"]},
              "paired": bootstrap(matched, "candidate", "espn")}
    report["beats_espn"] = report["paired"]["interval_sequential"][1] < 0
    (output / "round1_confirmation.json").write_text(json.dumps(report, indent=2) + "\n")
    matched[["game_id", "id", "game_date", "target_seconds", "clock_display_value",
             "home_score", "away_score", "home_win", "candidate", "espn"]].to_csv(
                 output / "round1_matched_predictions.csv", index=False)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["develop", "confirm"])
    parser.add_argument("--data", type=Path, default=Path(".data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "round1_confirmation.json").exists():
        parser.error("Round 1 is already scored. Use a fresh holdout for the next round.")
    if args.stage == "develop" and (args.output / "round1_development.json").exists():
        parser.error("Round 1 is already frozen.")
    action = train if args.stage == "develop" else confirm
    action(args.data, args.output)
