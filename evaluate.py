"""Train on 2024, choose shooting parameters in 2025, and test on 2026."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss

from data import extract_shots, infer_offense, load_plays
from espn import match_forecast
from possession import PossessionModel, extract_trips, take_elo
from shooting import filter_form, fit_static, static_probability

STATE_FEATURES = ["margin", "remaining", "offense_home", "elo_edge",
                  "recent_margin_change", "target_seconds"]


def losses(outcome, forecast):
    forecast = np.clip(forecast, 0.001, 0.999)
    return -(outcome * np.log(forecast) + (1 - outcome) * np.log1p(-forecast))


def score(outcome, forecast):
    return {"log_loss": float(losses(outcome, forecast).mean()),
            "brier": float(brier_score_loss(outcome, forecast))}


def paired_interval(games, outcome, forecast, reference):
    difference = losses(outcome, forecast) - losses(outcome, reference)
    by_game = pd.DataFrame({"game": games, "difference": difference}).groupby("game").difference.mean()
    rng = np.random.default_rng(117)
    draws = rng.choice(by_game.to_numpy(), (2000, len(by_game))).mean(axis=1)
    return {"game_weighted_delta": float(by_game.mean()),
            "bootstrap_95": np.quantile(draws, [0.025, 0.975]).tolist()}


def make_snapshots(plays, elo):
    after_play = infer_offense(plays)
    plays = plays.assign(offense_home=np.where(after_play.isna(), -1, after_play.eq(plays.home_team_id)))
    third = plays.loc[plays.period.eq(4) & plays.remaining.gt(0)].copy()
    result = []
    for seconds in [360, 180, 60]:
        eligible = third[third.remaining.ge(seconds)]
        snapshots = eligible.groupby("game_id", sort=False).tail(1).copy()
        snapshots["target_seconds"] = seconds
        result.append(snapshots)
    snapshots = pd.concat(result).reset_index(drop=True)
    snapshots["id"] = snapshots.id.astype(str)
    snapshots["elo_edge"] = snapshots.game_id.map(elo)
    # The most recent observed score at least 90 seconds before the forecast.
    prior = []
    games = {key: game for key, game in plays.groupby("game_id", sort=False)}
    for state in snapshots.itertuples():
        game = games[state.game_id]
        old = game[(game.period.le(4)) & (game.remaining.ge(state.remaining + 90))]
        prior.append(state.margin - old.margin.iat[-1] if len(old) else 0)
    snapshots["recent_margin_change"] = prior
    return snapshots


def team_form(snapshots, shots, form):
    games = {key: game for key, game in shots.assign(form=form).groupby("game_id", sort=False)}
    forms = []
    for state in snapshots.itertuples():
        game = games.get(state.game_id)
        if game is None:
            forms.append((0., 0.))
            continue
        prior = game[game.game_play_number.le(state.game_play_number)]
        now = 2880 - state.remaining
        values = []
        for team in [state.home_team_id, state.away_team_id]:
            recent = prior[prior.team_id.eq(team)].tail(12)
            if recent.empty:
                values.append(0.)
                continue
            usage = recent.shooter.value_counts()
            latest = recent.drop_duplicates("shooter", keep="last")
            weight = latest.shooter.map(usage).to_numpy() / len(recent)
            age = np.maximum(0, now - latest.elapsed.to_numpy())
            values.append(float(np.sum(latest.form.to_numpy() * np.exp2(-age / 150) * weight)))
        forms.append(values)
    return np.array(forms)


def practical_calibration(snapshots, forecast):
    bands = pd.cut(forecast, np.linspace(0, 1, 11), include_lowest=True)
    reliability = pd.DataFrame({"band": bands, "forecast": forecast, "outcome": snapshots.home_win})
    values = reliability.groupby("band", observed=True).agg(
        n=("outcome", "size"), forecast=("forecast", "mean"), observed=("outcome", "mean"),
    )
    return values.round(5).reset_index().assign(band=lambda table: table.band.astype(str)).to_dict("records")


def run(directory, output, paths):
    seasons = [load_plays(directory, season) for season in (2024, 2025, 2026)]
    combined = pd.concat(seasons, ignore_index=True)
    elo = take_elo(combined)
    shots = [extract_shots(season) for season in seasons]
    historical = fit_static(shots[0])
    validation = static_probability(historical, shots[1])
    test = static_probability(historical, shots[2])
    candidates = [(0., 150), (0.15, 150), (0.30, 150), (0.45, 150), (0.30, 360)]
    calibration = []
    for scale, half_life in candidates:
        estimate, _ = filter_form(shots[1], validation, scale, half_life)
        calibration.append({"scale": scale, "half_life_s": half_life,
                            **score(shots[1].made.to_numpy(), estimate)})
    candidate = min(calibration[1:], key=lambda item: item["log_loss"])
    active, latent = filter_form(shots[2], test, candidate["scale"], candidate["half_life_s"])
    shot_results = {
        "attempts": len(test), "validation": calibration, "nonzero_candidate": candidate,
        "validation_prefers_update": candidate["log_loss"] < calibration[0]["log_loss"],
        "static": score(shots[2].made.to_numpy(), test),
        "updated": score(shots[2].made.to_numpy(), active),
        "comparison": paired_interval(shots[2].game_id, shots[2].made.to_numpy(), active, test),
    }
    print(f"Shooting evaluation complete on {len(test):,} attempts.", flush=True)
    states = [make_snapshots(season, elo) for season in seasons]
    training = pd.concat(states[:2])
    test_states = states[2]
    outcome = test_states.home_win.to_numpy()
    baseline = HistGradientBoostingClassifier(max_iter=180, max_leaf_nodes=12, learning_rate=0.05,
                                              l2_regularization=3, random_state=19)
    baseline.fit(training[STATE_FEATURES], training.home_win)
    test_states["boosting"] = baseline.predict_proba(test_states[STATE_FEATURES])[:, 1]
    training_trips = pd.concat([extract_trips(season, elo) for season in seasons[:2]])
    simulator = PossessionModel().fit(training_trips)
    forms = team_form(test_states, shots[2], latent)
    test_states["home_form"] = forms[:, 0]
    test_states["away_form"] = forms[:, 1]
    fixed, updated = [], []
    for state in test_states.itertuples():
        seed = int(state.game_id) ^ int(state.target_seconds)
        plain = simulator.predict(state, paths=paths, seed=seed)
        fixed.append(plain)
        updated.append(simulator.predict(state, state.home_form, state.away_form, paths, seed)
                       if state.home_form or state.away_form else plain)
    test_states["sim_static"], test_states["sim_updated"] = fixed, updated
    available = directory / "espn"
    matches = []
    for game_id, rows in test_states.groupby("game_id"):
        path = available / f"{game_id}.json"
        if path.exists():
            matches.extend(match_forecast(path, rows))
    benchmarks = ["boosting", "sim_static", "sim_updated"]
    report = {
        "game_count": int(test_states.game_id.nunique()), "snapshots": len(test_states),
        "training_trips": len(training_trips), "paths_per_snapshot": paths,
        "shooting": shot_results,
        "win": {name: score(outcome, test_states[name]) for name in benchmarks},
        "win_comparisons": {
            name: paired_interval(test_states.game_id, outcome, test_states.sim_updated, test_states[name])
            for name in ["boosting", "sim_static"]},
        "win_by_clock": {str(clock): {name: score(rows.home_win.to_numpy(), rows[name]) for name in benchmarks}
                         for clock, rows in test_states.groupby("target_seconds")},
        "calibration": {name: practical_calibration(test_states, test_states[name]) for name in benchmarks},
    }
    if matches:
        test_states = test_states.merge(pd.DataFrame(matches), on=["game_id", "id"], how="left", validate="one_to_one")
        subset = test_states.dropna(subset=["espn"])
        report["espn"] = {
            "games": int(subset.game_id.nunique()), "snapshots": len(subset),
            "scores": {name: score(subset.home_win.to_numpy(), subset[name])
                       for name in benchmarks + ["espn"]},
            "sim_updated_vs_espn": paired_interval(subset.game_id, subset.home_win.to_numpy(),
                                                  subset.sim_updated, subset.espn),
        }
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    columns = ["game_id", "id", "game_date", "period", "clock_display_value", "target_seconds",
               "remaining", "home_score", "away_score", "offense_home", "home_win", "home_form",
               "away_form", *benchmarks]
    if "espn" in test_states:
        columns.append("espn")
    test_states[columns].to_csv(output / "forecast_snapshots.csv", index=False)
    print(json.dumps(report["win"], indent=2), flush=True)
    if "espn" in report:
        print(json.dumps(report["espn"], indent=2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path(".data"))
    cli.add_argument("--output", type=Path, default=Path("results"))
    cli.add_argument("--paths", type=int, default=1024)
    args = cli.parse_args()
    if args.paths < 1:
        cli.error("--paths must be positive")
    run(args.data, args.output, args.paths)
