"""Cache public ESPN game summaries and match forecasts by exact play ID."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from data import load_plays


def fetch_summary(game_id):
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={int(game_id)}"
    with urlopen(Request(url, headers={"User-Agent": "NBA forecast research"}), timeout=12) as response:
        return json.load(response)


def fetch_scoreboard(day):
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={day:%Y%m%d}"
    with urlopen(Request(url, headers={"User-Agent": "NBA forecast research"}), timeout=12) as response:
        return json.load(response)


def download(game_id, directory):
    path = directory / f"{game_id}.json"
    if path.exists():
        return
    for attempt in range(3):
        try:
            body = fetch_summary(game_id)
        except (URLError, OSError, HTTPException, ValueError) as error:
            if attempt == 2:
                print(f"ESPN game {game_id}: {error}")
            continue
        pending = path.with_suffix(".download")
        pending.write_text(json.dumps(body, separators=(",", ":")))
        pending.replace(path)
        return


def match_forecast(path, states):
    game = json.loads(path.read_bytes())
    probabilities = {str(item["playId"]): item["homeWinPercentage"]
                     for item in game.get("winprobability", []) if "homeWinPercentage" in item}
    plays = {str(item["id"]): item for item in game.get("plays", [])}
    matches = []
    for state in states.itertuples():
        key = str(state.id)
        raw = plays.get(key, {})
        if (key in probabilities and raw.get("homeScore") == state.home_score
                and raw.get("awayScore") == state.away_score
                and raw.get("period", {}).get("number") == state.period
                and raw.get("clock", {}).get("displayValue") == state.clock_display_value):
            matches.append({"game_id": state.game_id, "id": key, "espn": probabilities[key]})
    return matches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--games", type=int, default=120)
    parser.add_argument("--directory", type=Path, default=Path(".data"))
    args = parser.parse_args()
    directory = args.directory / "espn"
    directory.mkdir(parents=True, exist_ok=True)
    game_ids = np.sort(load_plays(args.directory, args.season).game_id.unique())
    chosen = np.random.default_rng(407).choice(game_ids, min(args.games, len(game_ids)), replace=False)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda game: download(game, directory), chosen))
    print(f"Cached {sum((directory / f'{game}.json').exists() for game in chosen)} of {len(chosen)} requested summaries.")
