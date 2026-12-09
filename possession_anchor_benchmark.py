"""Compare a possession-level BPI anchor with the production output adjustment."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from data import infer_offense
from evaluate import paired_interval, score
from improve import features
from live import read_plays
from pregame_prior import anchored_probability, recorded_prior
from regulation import SIMULATION_FIELDS, shooting_forms, train
from regulation_archive import opening_possessions


MODEL_NAMES = ("possession_anchor", "spread_possession_anchor", "output_anchor", "rolling_elo", "espn", "kalshi")
CORE_URL = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{0}/competitions/{0}/predictor"


def read_json(path):
    return json.loads(path.read_bytes())


def fetch_projection(game_id, directory):
    path = directory / f"{game_id}.json"
    if path.exists():
        return
    try:
        with urlopen(CORE_URL.format(game_id), timeout=15) as response:
            payload = json.load(response)
    except HTTPError as error:
        if error.code == 404:
            return
        raise
    pending = path.with_suffix(".partial")
    pending.write_text(json.dumps(payload) + "\n")
    pending.replace(path)


def archived_prior(path, home_id, away_id):
    if not path.exists():
        return None
    payload = read_json(path)
    if not isinstance(payload.get("lastModified"), str):
        return None
    estimates = {}
    for side, team_id in (("homeTeam", home_id), ("awayTeam", away_id)):
        team = payload.get(side, {})
        reference = team.get("team", {}).get("$ref", "").split("?")[0]
        if reference.rsplit("/", 1)[-1] != str(team_id):
            return None
        for stat in team.get("statistics", []):
            if stat.get("name") == "gameProjection":
                value = float(stat["displayValue"]) / 100
                if 0 < value < 1:
                    estimates[side] = value
                break
    home = estimates.get("homeTeam")
    away = estimates.get("awayTeam")
    if home is None and away is None:
        return None
    if home is not None and away is not None and abs(home + away - 1) > 0.002:
        return None
    return (home if home is not None else round(1 - away, 3)), payload["lastModified"]


def opening_state(payload, edge):
    competition = payload["header"]["competitions"][0]
    if competition.get("neutralSite"):
        return None
    opening = next((play for play in payload["plays"]
                    if play.get("period", {}).get("number") == 1
                    and play.get("clock", {}).get("displayValue") == "12:00"
                    and play.get("homeScore") == play.get("awayScore") == 0), None)
    if opening is None:
        return None
    prefix = read_plays(payload, str(opening["id"]))
    state = prefix.iloc[-1].to_dict()
    offense = infer_offense(prefix).iloc[-1]
    state["offense_home"] = -1 if pd.isna(offense) else int(offense == state["home_team_id"])
    state["opening_home"] = int(opening_possessions(prefix)[0].get(state["game_id"], -1))
    state.update(elo_edge=edge, home_team_spread=np.nan, game_spread_available=False)
    return state


def hybrid(bundle, states, forms, paths, weights, use_spread=False):
    if not use_spread:
        states = states.assign(game_spread_available=False)
    direct = bundle["direct"].predict_proba(features(states, "diffusion_spread"))[:, 1]
    simulated = bundle["regulation"].predict(states[SIMULATION_FIELDS], forms, paths)
    weight = np.where(states.period.lt(4), weights["early"], weights["late"])
    return (1 - weight) * direct + weight * simulated


def implied_edges(bundle, priors, opening_paths, weights):
    """Invert the synthetic 0–0 forecast without fitting on evaluation outcomes."""
    grid = np.arange(-600.0, 601.0, 25)
    opening = pd.DataFrame({
        "game_id": 0, "id": "0", "period": 1, "clock": 720., "remaining": 2880.,
        "margin": 0, "offense_home": -1, "opening_home": -1, "elo_edge": grid,
        "home_team_spread": np.nan, "game_spread_available": False,
    })
    probabilities = hybrid(bundle, opening, np.zeros((len(grid), 2)), opening_paths, weights)
    fitted = IsotonicRegression(increasing=True).fit_transform(grid, probabilities)
    if fitted[-1] <= fitted[0]:
        raise ValueError("Opening probability did not increase over the strength grid.")
    # On a plateau, map its probability to the midpoint of the equivalent Elo values.
    inverse = pd.DataFrame({"p": fitted, "edge": grid}).groupby("p").edge.mean()
    clamped = (priors < inverse.index[0]) | (priors > inverse.index[-1])
    return np.interp(priors, inverse.index, inverse.to_numpy()), clamped


def season_panel(args, year, market, weights):
    name = f"regulation_forecasts_{year}_1024" + ("_kalshi" if year < 2027 else "")
    states = pd.read_parquet(args.results / f"{name}.parquet")
    states["id"] = states.id.astype(str)
    rows = states.merge(market, on=["game_id", "id"], validate="one_to_one")
    if not rows.outcome.eq(rows.home_win).all():
        raise ValueError("The benchmark and play-by-play disagree on a winner.")
    games = rows.drop_duplicates("game_id").sort_values(["game_date", "game_id"])
    pool_size = len(games)
    if args.max_games and len(games) > args.max_games:
        games = games.sample(args.max_games, random_state=117).sort_values(["game_date", "game_id"])
    directory = args.data / "espn_pregame_predictor"
    if args.fetch_bpi:
        directory.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda gid: fetch_projection(gid, directory), games.game_id))
    openings, audit = [], {"matched_games": pool_size, "considered_games": len(games),
                           "missing_prior": 0, "missing_opening_or_neutral": 0}
    for game in games.itertuples():
        gid = game.game_id
        capture = recorded_prior(args.results / f"espn_feed_{gid}.jsonl.gz", gid)
        prior = capture
        source = "captured"
        if prior is None and args.prior_source == "archived":
            prior = archived_prior(directory / f"{gid}.json", game.home_team_id, game.away_team_id)
            source = "archived"
        if prior is None:
            audit["missing_prior"] += 1
            continue
        payload = read_json(args.data / "espn" / f"{gid}.json")
        state = opening_state(payload, game.elo_edge)
        if state is None:
            audit["missing_opening_or_neutral"] += 1
            continue
        tip = payload["header"]["competitions"][0]["date"]
        state.update(prior=prior[0], prior_source=source, prior_timestamp=prior[1],
                     prior_timestamp_after_scheduled_tip=pd.Timestamp(prior[1]) > pd.Timestamp(tip))
        openings.append(state)
    if not openings:
        return pd.DataFrame(), audit

    opening = pd.DataFrame(openings)
    live_bundle = args.results / f"live_regulation_{year}.joblib"
    saved_bundle = args.data / "espn_prior_opening_1024" / f"model_{year}.joblib"
    cache = args.data / "regulation_v1"
    if live_bundle.exists() and year == 2027:
        bundle = joblib.load(live_bundle)
    elif saved_bundle.exists():
        bundle = joblib.load(saved_bundle)
    else:
        bundle = train(args.data / "archive_v1", cache, year)

    opening["opening_probability"] = hybrid(bundle, opening, np.zeros((len(opening), 2)), args.paths, weights)
    opening["effective_elo"], clipped = implied_edges(bundle, opening.prior.to_numpy(), args.opening_paths, weights)
    audit.update(archived_priors=int(opening.prior_source.eq("archived").sum()),
                 captured_priors=int(opening.prior_source.eq("captured").sum()),
                 prior_timestamp_after_scheduled_tip=int(opening.prior_timestamp_after_scheduled_tip.sum()),
                 priors_outside_strength_grid=int(clipped.sum()))
    metadata = ["game_id", "prior", "prior_source", "prior_timestamp", "opening_probability", "effective_elo"]
    rows = rows.merge(opening[metadata], on="game_id", validate="many_to_one")
    rows = rows.sort_values(["game_id", "game_play_number"]).reset_index(drop=True)
    forms = shooting_forms(bundle, args.data / "archive_v1", year, rows, rows.game_id.unique())
    # Both passes use identical play order and per-batch seeds.
    rows["rolling_elo"] = hybrid(bundle, rows, forms, args.paths, weights)
    rows["possession_anchor"] = hybrid(bundle, rows.assign(elo_edge=rows.effective_elo), forms, args.paths, weights)
    # The spread is used only when it exists. The BPI-implied point estimate
    # supplies the fallback, preserving the live model's no-spread behavior.
    bpi_points = rows.effective_elo * 1.1 / 50
    spread = rows.home_team_spread.where(rows.game_spread_available, bpi_points)
    rows["spread_possession_anchor"] = hybrid(
        bundle,
        rows.assign(elo_edge=spread / 1.1 * 50, home_team_spread=spread,
                    game_spread_available=True),
        forms, args.paths, weights, use_spread=True)
    rows["output_anchor"] = [
        anchored_probability(r.rolling_elo, r.opening_probability, r.prior, r.remaining)
        for r in rows.itertuples()
    ]
    return rows, audit


def metrics(rows):
    return {"games": int(rows.game_id.nunique()), "plays": len(rows),
            "scores": {name: score(rows.outcome, rows[name]) for name in MODEL_NAMES},
            "possession_anchor_log_loss_vs": {
                name: paired_interval(rows.game_id, rows.outcome, rows.possession_anchor, rows[name])
                for name in MODEL_NAMES[1:]
            }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/possession_anchor_evaluation.json"))
    parser.add_argument("--season", type=int, choices=(2025, 2026, 2027), nargs="+", default=[2025, 2026, 2027])
    parser.add_argument("--paths", type=int, default=1024)
    parser.add_argument("--opening-paths", type=int, default=4096)
    parser.add_argument("--max-games", type=int, help="Limit games per season for a smoke run.")
    parser.add_argument("--prior-source", choices=("archived", "captured"), default="archived")
    parser.add_argument("--fetch-bpi", action="store_true", help="Cache missing archived ESPN BPI records.")
    args = parser.parse_args()
    if min(args.paths, args.opening_paths, args.max_games or 1) < 1 or args.max_games == 0:
        parser.error("Path counts and any game limit must be positive.")
    if args.fetch_bpi and args.prior_source == "captured":
        parser.error("--fetch-bpi retrieves only archived records.")

    manifest = read_json(args.results / "regulation_selection.json")
    weights = {key: value["weight"] for key, value in manifest["horizons"].items()}
    market = pd.read_csv(args.results / "kalshi_full_1024_archive_matched.csv", dtype={"play_id": str})
    market = market.rename(columns={"play_id": "id"})[["game_id", "id", "outcome", "espn", "kalshi"]]
    report = {"prior_source_policy": args.prior_source, "paths": args.paths, "opening_paths": args.opening_paths,
              "game_limit_per_season": args.max_games, "coverage": {}, "by_season": {},
              "archive_timing": "Archived BPI records may differ from the published pre-tip value."}
    panels = []
    for year in sorted(set(args.season)):
        rows, audit = season_panel(args, year, market, weights)
        report["coverage"][year] = audit
        if not rows.empty:
            panels.append(rows)
            report["by_season"][year] = metrics(rows)
        print(year, audit, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if panels:
        all_rows = pd.concat(panels, ignore_index=True)
        report["overall"] = metrics(all_rows)
        report["by_quarter"] = {int(q): metrics(group) for q, group in all_rows.groupby("period")}
        bins = pd.cut(all_rows.margin.abs(), [-1, 7, 15, np.inf], labels=["0–7", "8–15", "16+"])
        report["by_deficit"] = {str(group): metrics(rows) for group, rows in all_rows.groupby(bins, observed=True)}
        report["by_quarter_and_deficit"] = {
            f"Q{quarter}, {deficit}": metrics(rows)
            for (quarter, deficit), rows in all_rows.groupby(["period", bins], observed=True)
        }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not panels:
        parser.exit(1, "No matched games with the requested prior source. Coverage was written to the report.\n")
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
