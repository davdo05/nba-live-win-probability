"""Compare archived NBA forecasts with the last completed Kalshi quote interval."""
import argparse
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import pandas as pd

from espn import fetch_summary
from evaluate import paired_interval, score
from regulation import forecast_season, train


BASE = "https://external-api.kalshi.com/trade-api/v2"
SERIES = "KXNBAGAME"
EASTERN = ZoneInfo("America/New_York")
ALIASES = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA",
           "UT": "UTA", "WSH": "WAS", "BKN": "BKN"}
STATE = ["game_id", "id", "period", "clock_display_value", "home_score", "away_score",
         "home_win", "game_date", "home_team_id", "away_team_id", "direct"]


def api(route, **query):
    request = Request(BASE + route + "?" + urlencode(query), headers={"User-Agent": "NBA forecast research"})
    for retry in range(4):
        try:
            with urlopen(request, timeout=15) as response:
                return json.load(response)
        except HTTPError as error:
            if error.code != 429 and error.code < 500:
                raise
            if retry == 3:
                raise
        except URLError:
            if retry == 3:
                raise
        time.sleep(1.5 ** retry)


def markets(cache, historical):
    name = cache / ("historical_markets.json" if historical else "recent_markets.json")
    if name.exists():
        return json.loads(name.read_text())
    route = "/historical/markets" if historical else "/markets"
    entries = []
    cursor = ""
    while True:
        page = api(route, series_ticker=SERIES, limit=1000, **({"cursor": cursor} if cursor else {}))
        entries.extend(page["markets"])
        cursor = page.get("cursor")
        if not cursor:
            name.write_text(json.dumps(entries))
            return entries


def competition(summary):
    return summary["header"]["competitions"][0]


def team_code(team):
    abbr = team["abbreviation"]
    return ALIASES.get(abbr, abbr)


def team_codes(folder, game_ids):
    result = {}
    for game_id in game_ids:
        path = folder / f"{game_id}.json"
        if path.exists():
            for row in competition(json.loads(path.read_text()))["competitors"]:
                team = row["team"]
                result[int(team["id"])] = team_code(team)
    return result


def event_ticker(date, away, home):
    return SERIES + "-" + date.strftime("%y%b%d").upper() + away + home


def market_key(row, codes):
    home, away = codes.get(row.home_team_id), codes.get(row.away_team_id)
    if home and away:
        return event_ticker(pd.Timestamp(row.game_date).date(), away, home) + "-" + home


def checkpoints(states, summary):
    events = {str(row["id"]): row for row in summary.get("plays", [])}
    espn = {str(row["playId"]): row.get("homeWinPercentage") for row in summary.get("winprobability", [])}
    ordered = sorted(events.values(), key=lambda row: int(row["sequenceNumber"]))
    last_ts = 0.
    monotone = {}
    for row in ordered:
        if row.get("wallclock"):
            ts = datetime.fromisoformat(row["wallclock"].replace("Z", "+00:00")).timestamp()
            # Equal timestamps are common. Backdated events are not reliable joins.
            if ts >= last_ts:
                monotone[str(row["id"])] = ts
                last_ts = ts
    matches = []
    for state in states.itertuples(index=False):
        row = events.get(str(state.id), {})
        ts = monotone.get(str(state.id))
        if (ts is None or row.get("period", {}).get("number") != state.period
                or row.get("clock", {}).get("displayValue") != state.clock_display_value
                or row.get("homeScore") != state.home_score or row.get("awayScore") != state.away_score):
            continue
        matches.append({"game_id": int(state.game_id), "play_id": str(state.id), "quarter": int(state.period),
                        "timestamp": ts, "outcome": int(state.home_win), "model": state.model,
                        "espn": espn.get(str(state.id))})
    return matches


def quotes(entry, start, end, cache):
    ticker = entry["ticker"]
    target = cache / (ticker + ".json")
    if target.exists():
        return json.loads(target.read_text())
    route = (f"/historical/markets/{ticker}/candlesticks" if entry["historical"] else
             f"/series/{SERIES}/markets/{ticker}/candlesticks")
    data = api(route, start_ts=start, end_ts=end, period_interval=1)["candlesticks"]
    target.write_text(json.dumps(data))
    return data


def compare_game(job, espn_dir, cache):
    states, entry = job
    game_id = int(states.game_id.iat[0])
    path = espn_dir / f"{game_id}.json"
    try:
        if path.exists():
            summary = json.loads(path.read_text())
        else:
            summary = fetch_summary(game_id)
            path.write_text(json.dumps(summary))
        game = competition(summary)
        teams = {row["homeAway"]: team_code(row["team"]) for row in game["competitors"]}
        date = datetime.fromisoformat(game["date"].replace("Z", "+00:00")).astimezone(EASTERN).date()
        expected = event_ticker(date, teams["away"], teams["home"])
        if entry["ticker"] != expected + "-" + teams["home"]:
            return "contract_mismatch", []
        if entry["result"] != ("yes" if states.home_win.iat[0] else "no"):
            return "outcome_mismatch", []
        matches = checkpoints(states, summary)
        if not matches:
            return "no_timestamp_matches", []
        tip = datetime.fromisoformat(game["date"].replace("Z", "+00:00")).timestamp()
        start = int(min(tip, min(row["timestamp"] for row in matches))) - 900
        end = int(tip) + 6 * 3600
        data = quotes(entry, start, end, cache)
    except (OSError, ValueError, KeyError) as error:
        return f"source_error:{getattr(error, 'code', type(error).__name__)}", []
    priced = []
    for candle in data:
        bid_fields = candle.get("yes_bid", {})
        ask_fields = candle.get("yes_ask", {})
        bid = bid_fields.get("close_dollars", bid_fields.get("close"))
        ask = ask_fields.get("close_dollars", ask_fields.get("close"))
        if bid is None or ask is None:
            continue
        bid, ask = float(bid), float(ask)
        if 0 <= bid <= ask <= 1:
            priced.append((candle["end_period_ts"], (bid + ask) / 2))
    priced.sort()
    ends = [row[0] for row in priced]
    rows = []
    for row in matches:
        index = bisect_right(ends, row["timestamp"]) - 1
        if index >= 0:
            end, mid = priced[index]
            age = row["timestamp"] - end
            if age <= 90:
                rows.append({**row, "contract": entry["ticker"], "kalshi": mid, "quote_age_seconds": age})
    return ("matched" if rows else "no_market_price_matches"), rows


def summarize(rows):
    if rows.empty:
        return {}
    result = {"games": int(rows.game_id.nunique()), "plays": len(rows),
              "mean_quote_age_seconds": float(rows.quote_age_seconds.mean()),
              "model": score(rows.outcome, rows.model), "kalshi": score(rows.outcome, rows.kalshi),
              "model_minus_kalshi": paired_interval(rows.game_id, rows.outcome, rows.model, rows.kalshi)}
    common = rows.dropna(subset=["espn"])
    if not common.empty:
        result["three_way"] = {"games": int(common.game_id.nunique()), "plays": len(common),
                               **{key: score(common.outcome, common[key]) for key in ("model", "kalshi", "espn")}}
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--panel", choices=["full", "late"], required=True)
    cli.add_argument("--paths", type=int, choices=[256, 1024], default=256,
                     help="Simulation paths for the full-game panel.")
    cli.add_argument("--all-seasons", action="store_true", help="Fit the full-game model for all overlap seasons.")
    args = cli.parse_args()
    results = Path("results")
    espn_dir = Path(".data/espn")
    cache = Path(".data/kalshi")
    cache.mkdir(parents=True, exist_ok=True)
    recent = pd.read_parquet(results / "regulation_forecasts_2027_256.parquet")
    codes = team_codes(espn_dir, recent.game_id.unique())
    if args.panel == "full" and args.paths != 256:
        recent = pd.read_parquet(results / f"regulation_forecasts_2027_{args.paths}.parquet")
    catalog = {}
    for historical in [False, True] if args.panel == "late" or args.all_seasons else [False]:
        for entry in markets(cache, historical):
            if entry.get("result") in {"yes", "no"} and entry["ticker"].startswith(SERIES + "-"):
                catalog[entry["ticker"]] = {**entry, "historical": historical}
    results_by_year = {}
    all_rows = []
    label = f"full_{args.paths}" if args.panel == "full" and args.paths != 256 else args.panel
    years = (2027,) if args.panel == "full" and not args.all_seasons else tuple(range(2023, 2028))
    if args.all_seasons:
        label += "_archive"
    for year in years:
        unavailable = 0
        if args.panel == "full":
            source = recent
            if year != 2027:
                regulation_cache = Path(".data/regulation_v1")
                archive = Path(".data/archive_v1")
                states = pd.read_parquet(regulation_cache / str(year) / "checkpoints.parquet")
                games = states.drop_duplicates("game_id")
                ids = [r.game_id for r in games.itertuples() if market_key(r, codes) in catalog]
                unavailable = len(games) - len(ids)
                if not ids:
                    results_by_year[str(year)] = {"candidate_games": len(games),
                                                  "coverage": {"no_settled_contract": unavailable}, "scores": {}}
                    continue
                path = results / f"regulation_forecasts_{year}_{args.paths}_kalshi.parquet"
                if path.exists():
                    source = pd.read_parquet(path)
                else:
                    print(f"Fitting {year}: {len(ids)} games with contracts", flush=True)
                    fitted = train(archive, regulation_cache, year)
                    source = forecast_season(fitted, archive, regulation_cache, year, args.paths, game_ids=ids)
                    source.to_parquet(path.with_suffix(".partial"), index=False)
                    path.with_suffix(".partial").replace(path)
            weight = source.period.map({1: .25, 2: .25, 3: .25, 4: .10})
            simulation = source.markov_with_form
        else:
            source = pd.read_parquet(results / f"sequence_forecasts_{year}_512.parquet")
            weight, simulation = .50, source.markov_substitutions
        forecasts = source[STATE].assign(model=(1 - weight) * source.direct + weight * simulation)
        coverage = Counter()
        if unavailable:
            coverage["no_settled_contract"] = unavailable
        jobs = []
        for _, states in forecasts.groupby("game_id"):
            row = states.iloc[0]
            ticker = market_key(row, codes)
            if ticker is None:
                coverage["unknown_team"] += 1
                continue
            entry = catalog.get(ticker)
            if entry is None:
                coverage["no_settled_contract"] += 1
                continue
            jobs.append((states, entry))
        matches = []
        with ThreadPoolExecutor(max_workers=5) as pool:
            for status, rows in pool.map(lambda job: compare_game(job, espn_dir, cache), jobs):
                coverage[status] += 1
                matches.extend(rows)
        results_by_year[str(year)] = {"candidate_games": int(forecasts.game_id.nunique()) + unavailable,
                                      "coverage": dict(coverage),
                                      "scores": summarize(pd.DataFrame(matches))}
        print(year, json.dumps(results_by_year[str(year)]), flush=True)
        all_rows.extend(matches)
        pd.DataFrame(all_rows).to_csv(results / f"kalshi_{label}_matched.csv", index=False)
        pooled = pd.DataFrame(all_rows)
        (results / f"kalshi_{label}_evaluation.json").write_text(json.dumps({
            "protocol": "retrospective, last one-minute home bid/ask midpoint at or before ESPN play wallclock",
            "panel": args.panel, "paths": args.paths if args.panel == "full" else 512,
            "seasons": results_by_year, "scores": summarize(pooled),
            "by_quarter": {str(quarter): summarize(rows) for quarter, rows in pooled.groupby("quarter")}
            if not pooled.empty else {},
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
