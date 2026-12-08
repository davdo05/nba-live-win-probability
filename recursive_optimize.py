"""Resumable chronological search over cached NBA win-probability forecasts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression

from espn import match_forecast
from evaluate import paired_interval, score
from data import load_plays

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DATA = ROOT / ".data"
DEV_YEARS = (2017, 2018)
HOLDOUT_YEARS = (2022, 2024)
PATHS = 256


def logit(probability):
    value = np.clip(np.asarray(probability, dtype=float), 1e-5, 1 - 1e-5)
    return np.log(value / (1 - value))


def read_predictions(year):
    path = RESULTS / f"regulation_forecasts_{year}_{PATHS}.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_parquet(path)


def stack_features(frame):
    remaining = frame.remaining.to_numpy(dtype=float)
    horizon = np.sqrt(remaining / 60 + 0.12)
    margin = np.clip(frame.margin.to_numpy(dtype=float) / horizon, -12, 12)
    period = frame.period.to_numpy(dtype=int)
    return np.column_stack([
        logit(frame.direct),
        logit(frame.markov_with_form),
        logit(frame.markov_static),
        margin,
        np.clip(margin / horizon, -12, 12),
        (period == 2).astype(float),
        (period == 3).astype(float),
        (period == 4).astype(float),
    ])


def matched(year, frame):
    records = []
    for game_id, states in frame.groupby("game_id", sort=False):
        path = DATA / "espn" / f"{game_id}.json"
        if path.exists():
            records.extend(match_forecast(path, states))
    if not records:
        raise ValueError(f"No exact ESPN matches for {year}")
    return frame.merge(pd.DataFrame(records), on=["game_id", "id"], validate="one_to_one")


def champion(frame):
    weight = np.where(frame.period.to_numpy() < 4, 0.25, 0.10)
    return (1 - weight) * frame.direct.to_numpy() + weight * frame.markov_with_form.to_numpy()


def fit_calibrator(training):
    model = LogisticRegression(C=0.25, solver="lbfgs", max_iter=1000)
    model.fit(stack_features(training), training.home_win)
    return model


def evaluate_candidates(calibrator, frame):
    frame = matched(frame.attrs.get("year", "unknown"), frame)
    baseline = champion(frame)
    calibrated = calibrator.predict_proba(stack_features(frame))[:, 1]
    return {
        "games": int(frame.game_id.nunique()),
        "plays": len(frame),
        "champion": score(frame.home_win, baseline),
        "calibrated": score(frame.home_win, calibrated),
        "calibrated_vs_champion": paired_interval(frame.game_id, frame.home_win,
                                                   calibrated, baseline),
    }


def phase_weights(training):
    grid = np.linspace(0, 1, 21)
    selected = {}
    for period in sorted(training.period.unique()):
        subset = training.loc[training.period.eq(period)]
        trials = {
            float(weight): score(subset.home_win,
                                 (1 - weight) * subset.direct + weight * subset.markov_with_form)["log_loss"]
            for weight in grid
        }
        selected[int(period)] = min(trials, key=trials.get)
    return selected


def phase_blend(frame, weights):
    weight = frame.period.map(weights).to_numpy(dtype=float)
    return (1 - weight) * frame.direct.to_numpy() + weight * frame.markov_with_form.to_numpy()


def fit_phase_calibrators(training, strength=0.5):
    models = {}
    for period in sorted(training.period.unique()):
        subset = training.loc[training.period.eq(period)]
        design = np.column_stack([logit(subset.direct), logit(subset.markov_with_form)])
        models[int(period)] = LogisticRegression(C=strength, solver="lbfgs", max_iter=1000).fit(
            design, subset.home_win)
    return models


def phase_calibrated(frame, models):
    result = np.empty(len(frame), dtype=float)
    for period, model in models.items():
        mask = frame.period.eq(period).to_numpy()
        subset = frame.loc[mask]
        design = np.column_stack([logit(subset.direct), logit(subset.markov_with_form)])
        result[mask] = model.predict_proba(design)[:, 1]
    return result


def add_recent_context(frame, year):
    plays = load_plays(DATA, year, season_types=(1, 2, 3, 4, 5, 6, 7))
    result = []
    for game_id, states in frame.groupby("game_id", sort=False):
        history = plays.loc[plays.game_id.eq(game_id)]
        for state in states.itertuples():
            recent = history.loc[history.period.eq(state.period)
                                 & history.remaining.le(state.remaining + 90)
                                 & history.remaining.ge(state.remaining)]
            sign = np.where(recent.team_id.eq(state.home_team_id), 1,
                            np.where(recent.team_id.eq(state.away_team_id), -1, 0))
            kinds = recent.type_text.fillna("").str.lower()
            fouls = history.loc[history.period.eq(state.period) & history.remaining.ge(state.remaining)]
            foul_sign = np.where(fouls.team_id.eq(state.home_team_id), 1,
                                 np.where(fouls.team_id.eq(state.away_team_id), -1, 0))
            foul_kinds = fouls.type_text.fillna("").str.lower()
            free_throw = kinds.str.contains("free throw", regex=False)
            pending_ft = 0.
            if free_throw.any():
                text = recent.loc[free_throw].type_text.iloc[-1]
                match = __import__("re").search(r"(\d) of (\d)", text, __import__("re").I)
                if match and match.group(1) != match.group(2):
                    pending_ft = float(int(match.group(2)) - int(match.group(1))) * sign[free_throw][-1]
            result.append((state.id, float((-sign[kinds.str.contains("turnover", regex=False)]).sum()),
                           float(sign[kinds.str.contains("offensive rebound", regex=False)].sum()),
                           float(sign[recent.shooting_play & recent.score_value.eq(3)].sum()),
                           float((-foul_sign[foul_kinds.str.contains("foul", regex=False)]).sum()),
                           pending_ft))
    context = pd.DataFrame(result, columns=["id", "recent_turnover", "recent_rebound", "recent_three",
                                            "foul_edge", "pending_ft_edge"])
    return frame.merge(context, on="id", how="left", validate="one_to_one").fillna({
        "recent_turnover": 0., "recent_rebound": 0., "recent_three": 0., "foul_edge": 0.,
        "pending_ft_edge": 0.
    })


def contextual_features(frame):
    base = stack_features(frame)
    horizon = np.sqrt(frame.remaining.to_numpy(dtype=float) / 60 + 0.12)
    context = np.column_stack([
        np.clip(frame.recent_turnover.to_numpy() / horizon, -12, 12),
        np.clip(frame.recent_rebound.to_numpy() / horizon, -12, 12),
        np.clip(frame.recent_three.to_numpy() / horizon, -12, 12),
        np.clip(frame.foul_edge.to_numpy() / horizon, -12, 12),
        np.clip(frame.pending_ft_edge.to_numpy() / horizon, -12, 12),
    ])
    return np.column_stack([base, context])


def choose_calibration_strength():
    candidates = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
    rows = []
    for strength in candidates:
        fold_losses = []
        for validation_year in DEV_YEARS:
            training = pd.concat([read_predictions(year) for year in DEV_YEARS
                                  if year != validation_year], ignore_index=True)
            validation = read_predictions(validation_year)
            models = fit_phase_calibrators(training, strength)
            fold_losses.append(score(validation.home_win, phase_calibrated(validation, models))["log_loss"])
        rows.append({"strength": strength, "leave_one_season_out_log_loss": float(np.mean(fold_losses))})
    return min(rows, key=lambda row: row["leave_one_season_out_log_loss"]), rows


def run():
    manifest = RESULTS / "optimization_ledger.json"
    ledger = json.loads(manifest.read_text()) if manifest.exists() else {
        "champion": "regulation blend 0.25 early, 0.10 late",
        "path_count": PATHS,
        "trials": [],
    }
    completed = {trial["name"] for trial in ledger["trials"]}
    if "quarter_calibration_v1" in completed and not (RESULTS / "live_regulation_calibrated_2027.joblib").exists():
        models = fit_phase_calibrators(pd.concat([read_predictions(year) for year in DEV_YEARS], ignore_index=True))
        joblib.dump(models, RESULTS / "phase_calibrators_v1.joblib")
        bundle = joblib.load(RESULTS / "live_regulation_2027.joblib")
        bundle["phase_calibrators"] = models
        joblib.dump(bundle, RESULTS / "live_regulation_calibrated_2027.joblib")
    if "calibrated_stack_v1" not in completed:
        training = pd.concat([read_predictions(year) for year in DEV_YEARS], ignore_index=True)
        calibrator = fit_calibrator(training)
        scores = {}
        for year in HOLDOUT_YEARS:
            frame = read_predictions(year)
            frame.attrs["year"] = year
            scores[str(year)] = evaluate_candidates(calibrator, frame)
        trial = {
            "name": "calibrated_stack_v1",
            "method": "chronological logistic stacking of direct and semi-Markov forecasts",
            "training_years": list(DEV_YEARS),
            "holdout_years": list(HOLDOUT_YEARS),
            "scores": scores,
            "promoted": all(scores[str(year)]["calibrated_vs_champion"]["game_weighted_delta"] < 0
                             for year in HOLDOUT_YEARS),
        }
        ledger["trials"].append(trial)
        manifest.write_text(json.dumps(ledger, indent=2) + "\n")
        print(json.dumps(trial, indent=2))
    elif "quarter_weights_v1" not in completed:
        training = pd.concat([read_predictions(year) for year in DEV_YEARS], ignore_index=True)
        weights = phase_weights(training)
        scores = {}
        for year in HOLDOUT_YEARS:
            frame = matched(year, read_predictions(year))
            baseline = champion(frame)
            candidate = phase_blend(frame, weights)
            scores[str(year)] = {
                "games": int(frame.game_id.nunique()),
                "plays": len(frame),
                "champion": score(frame.home_win, baseline),
                "phase_blend": score(frame.home_win, candidate),
                "phase_blend_vs_champion": paired_interval(frame.game_id, frame.home_win,
                                                            candidate, baseline),
            }
        trial = {
            "name": "quarter_weights_v1",
            "method": "chronological quarter-specific direct and semi-Markov blend",
            "training_years": list(DEV_YEARS),
            "selected_weights": weights,
            "holdout_years": list(HOLDOUT_YEARS),
            "scores": scores,
            "promoted": all(scores[str(year)]["phase_blend_vs_champion"]["game_weighted_delta"] < 0
                             for year in HOLDOUT_YEARS),
        }
        ledger["trials"].append(trial)
        manifest.write_text(json.dumps(ledger, indent=2) + "\n")
        joblib.dump(models, RESULTS / "phase_calibrators_v1.joblib")
        bundle = joblib.load(RESULTS / "live_regulation_2027.joblib")
        bundle["phase_calibrators"] = models
        joblib.dump(bundle, RESULTS / "live_regulation_calibrated_2027.joblib")
        print(json.dumps(trial, indent=2))
    elif "quarter_calibration_v1" not in completed:
        training = pd.concat([read_predictions(year) for year in DEV_YEARS], ignore_index=True)
        models = fit_phase_calibrators(training)
        scores = {}
        for year in HOLDOUT_YEARS:
            frame = matched(year, read_predictions(year))
            baseline = champion(frame)
            candidate = phase_calibrated(frame, models)
            scores[str(year)] = {
                "games": int(frame.game_id.nunique()),
                "plays": len(frame),
                "champion": score(frame.home_win, baseline),
                "phase_calibrated": score(frame.home_win, candidate),
                "phase_calibrated_vs_champion": paired_interval(frame.game_id, frame.home_win,
                                                                 candidate, baseline),
            }
        trial = {
            "name": "quarter_calibration_v1",
            "method": "quarter-specific logistic calibration of direct and semi-Markov probabilities",
            "training_years": list(DEV_YEARS),
            "holdout_years": list(HOLDOUT_YEARS),
            "scores": scores,
            "promoted": all(scores[str(year)]["phase_calibrated_vs_champion"]["game_weighted_delta"] < 0
                             for year in HOLDOUT_YEARS),
        }
        ledger["trials"].append(trial)
        manifest.write_text(json.dumps(ledger, indent=2) + "\n")
        print(json.dumps(trial, indent=2))
    elif "quarter_calibration_loso_v1" not in completed:
        selected, trials = choose_calibration_strength()
        training = pd.concat([read_predictions(year) for year in DEV_YEARS], ignore_index=True)
        models = fit_phase_calibrators(training, selected["strength"])
        scores = {}
        for year in HOLDOUT_YEARS:
            frame = matched(year, read_predictions(year))
            baseline = champion(frame)
            candidate = phase_calibrated(frame, models)
            scores[str(year)] = {
                "games": int(frame.game_id.nunique()),
                "plays": len(frame),
                "champion": score(frame.home_win, baseline),
                "phase_calibrated": score(frame.home_win, candidate),
                "phase_calibrated_vs_champion": paired_interval(frame.game_id, frame.home_win,
                                                                 candidate, baseline),
            }
        trial = {
            "name": "quarter_calibration_loso_v1",
            "method": "leave-one-season-out selection of quarter-wise logistic calibration strength",
            "training_years": list(DEV_YEARS),
            "selected": selected,
            "trials": trials,
            "holdout_years": list(HOLDOUT_YEARS),
            "scores": scores,
            "promoted": all(scores[str(year)]["phase_calibrated_vs_champion"]["game_weighted_delta"] < 0
                             for year in HOLDOUT_YEARS),
        }
        ledger["trials"].append(trial)
        manifest.write_text(json.dumps(ledger, indent=2) + "\n")
        print(json.dumps(trial, indent=2))
    elif "context_stack_v1" not in completed:
        training = pd.concat([add_recent_context(read_predictions(year), year) for year in DEV_YEARS],
                             ignore_index=True)
        model = LogisticRegression(C=0.1, solver="lbfgs", max_iter=1000).fit(
            contextual_features(training), training.home_win)
        scores = {}
        for year in HOLDOUT_YEARS:
            frame = add_recent_context(matched(year, read_predictions(year)), year)
            baseline = champion(frame)
            candidate = model.predict_proba(contextual_features(frame))[:, 1]
            scores[str(year)] = {
                "games": int(frame.game_id.nunique()),
                "plays": len(frame),
                "champion": score(frame.home_win, baseline),
                "context_stack": score(frame.home_win, candidate),
                "context_stack_vs_champion": paired_interval(frame.game_id, frame.home_win,
                                                              candidate, baseline),
            }
        trial = {
            "name": "context_stack_v1",
            "method": "causal 90-second turnovers, offensive rebounds and made threes",
            "training_years": list(DEV_YEARS),
            "holdout_years": list(HOLDOUT_YEARS),
            "scores": scores,
            "promoted": all(scores[str(year)]["context_stack_vs_champion"]["game_weighted_delta"] < 0
                             for year in HOLDOUT_YEARS),
        }
        ledger["trials"].append(trial)
        manifest.write_text(json.dumps(ledger, indent=2) + "\n")
        print(json.dumps(trial, indent=2))
    elif "foul_context_v1" not in completed:
        training = pd.concat([add_recent_context(read_predictions(year), year) for year in DEV_YEARS],
                             ignore_index=True)
        model = LogisticRegression(C=0.1, solver="lbfgs", max_iter=1000).fit(
            contextual_features(training), training.home_win)
        scores = {}
        for year in HOLDOUT_YEARS:
            frame = add_recent_context(matched(year, read_predictions(year)), year)
            baseline = champion(frame)
            candidate = model.predict_proba(contextual_features(frame))[:, 1]
            scores[str(year)] = {
                "games": int(frame.game_id.nunique()), "plays": len(frame),
                "champion": score(frame.home_win, baseline),
                "foul_context": score(frame.home_win, candidate),
                "foul_context_vs_champion": paired_interval(frame.game_id, frame.home_win,
                                                             candidate, baseline),
            }
        trial = {
            "name": "foul_context_v1",
            "method": "causal team-foul and pending-free-throw context added to the stack",
            "training_years": list(DEV_YEARS), "holdout_years": list(HOLDOUT_YEARS),
            "scores": scores,
            "promoted": all(scores[str(year)]["foul_context_vs_champion"]["game_weighted_delta"] < 0
                             for year in HOLDOUT_YEARS),
        }
        ledger["trials"].append(trial)
        manifest.write_text(json.dumps(ledger, indent=2) + "\n")
        print(json.dumps(trial, indent=2))
    elif "monte_carlo_1024_v1" not in completed:
        precision = json.loads((RESULTS / "regulation_precision_2024_1024.json").read_text())
        baseline = json.loads((RESULTS / "regulation_evaluation_2024.json").read_text())
        trial = {
            "name": "monte_carlo_1024_v1",
            "method": "same frozen model with 1,024 semi-Markov paths instead of 256",
            "training_years": [2017, 2018, 2023],
            "holdout_years": [2024],
            "baseline_256": baseline["all"],
            "paths_1024": precision["all"],
            "promoted": precision["all"]["scores"]["hybrid"]["log_loss"] < baseline["all"]["scores"]["hybrid"]["log_loss"],
        }
        ledger["trials"].append(trial)
        ledger["champion"] = "1,024-path semi-Markov hybrid; quarter calibration remains a separately tested 256-path bundle"
        ledger["path_count"] = 1024
        manifest.write_text(json.dumps(ledger, indent=2) + "\n")
        print(json.dumps(trial, indent=2))
    elif "precision_calibration_1024_v1" not in completed:
        report = json.loads((RESULTS / "regulation_precision_calibration_2024.json").read_text())
        trial = {
            "name": "precision_calibration_1024_v1",
            "method": report["method"],
            "training_years": report["training_years"],
            "holdout_years": [report["holdout_year"]],
            "hybrid": report["hybrid"],
            "calibrated": report["calibrated"],
            "calibrated_vs_hybrid": report["calibrated_vs_hybrid"],
            "promoted": report["calibrated_vs_hybrid"]["game_weighted_delta"] < 0,
        }
        ledger["trials"].append(trial)
        manifest.write_text(json.dumps(ledger, indent=2) + "\n")
        print(json.dumps(trial, indent=2))
    elif "form_shrinkage_005_120_v1" not in completed:
        report = json.loads((RESULTS / "regulation_form005_120_evaluation_2024.json").read_text())
        trial = {
            "name": "form_shrinkage_005_120_v1",
            "method": report["method"],
            "training_years": report["training_years"],
            "holdout_years": [report["holdout_year"]],
            "scores": report["all"],
            "promoted": report["all"]["scores"]["hybrid"]["log_loss"] < 0.39935868839723987,
        }
        ledger["trials"].append(trial)
        manifest.write_text(json.dumps(ledger, indent=2) + "\n")
        print(json.dumps(trial, indent=2))
    elif "prior_concentration_70_v1" not in completed:
        holdouts = {
            "2022": json.loads((RESULTS / "regulation_priorK70_evaluation_2022.json").read_text())["all"],
            "2024": json.loads((RESULTS / "regulation_priorK70_evaluation_2024.json").read_text())["all"],
        }
        trial = {
            "name": "prior_concentration_70_v1",
            "method": "empirical-Bayes player-zone prior with 70 pseudo-attempts",
            "training_years": [2017, 2018], "holdout_years": [2022, 2024],
            "scores": holdouts,
            "promoted": False,
        }
        ledger["trials"].append(trial)
        manifest.write_text(json.dumps(ledger, indent=2) + "\n")
        print(json.dumps(trial, indent=2))
    else:
        print(json.dumps(ledger, indent=2))


if __name__ == "__main__":
    run()
