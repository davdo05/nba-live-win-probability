"""Record the current NBA slate and keep a local dashboard archive."""
import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from espn import fetch_scoreboard
from kalshi_benchmark import event_ticker, team_code
from live_dashboard import read_records
from rolling_elo import EASTERN


def register(day, events, games, season):
    for event in events:
        if event["season"]["year"] != season:
            continue
        competition = event["competitions"][0]
        teams = {item["homeAway"]: item["team"] for item in competition["competitors"]}
        away, home = teams["away"], teams["home"]
        game_id = str(competition["id"])
        ticker = event_ticker(day, team_code(away), team_code(home)) + "-" + team_code(home)
        games[game_id] = {
            "id": game_id, "date": day.isoformat(), "game": event["name"],
            "home": home["displayName"], "away": away["displayName"], "tip": competition["date"],
            "log": f"rolling_{game_id}.jsonl", "kalshi_ticker": ticker,
            "schedule_status": competition["status"]["type"]["description"],
            "complete": competition["status"]["type"].get("completed", False),
        }


def run(args, children):
    model = Path("results") / f"live_regulation_{args.season}.joblib"
    if not model.exists():
        raise FileNotFoundError(model)
    index = Path("results/live_games.json")
    games = json.loads(index.read_text()) if index.exists() else {}
    previous = index.parent / "prospective_401937106.jsonl"
    if previous.exists():
        games.setdefault("401937106", {
            "id": "401937106", "date": "2026-12-07", "game": "Warriors at Pelicans",
            "home": "Pelicans", "away": "Warriors", "log": previous.name,
            "schedule_status": "Final", "complete": True,
        })
        market = index.parent / "prospective_401937106_kalshi_matched.csv"
        if market.exists():
            games["401937106"]["market_archive"] = market.name
    dashboard = subprocess.Popen([sys.executable, "live_dashboard.py", "--slate", str(index),
                                  "--port", str(args.port)])
    children["dashboard"] = dashboard
    workers = {}
    last_day = None
    initial_day = datetime.now(EASTERN).date()
    next_refresh = 0.
    while True:
        now = datetime.now(timezone.utc)
        day = now.astimezone(EASTERN).date()
        if time.monotonic() >= next_refresh:
            try:
                register(day, fetch_scoreboard(day)["events"], games, args.season)
            except (OSError, ValueError) as error:
                print(f"Scoreboard retry: {error}", flush=True)
                next_refresh = time.monotonic() + 30
            else:
                next_refresh = time.monotonic() + 120
                last_day = day
                partial = index.with_suffix(".partial")
                partial.write_text(json.dumps(games, indent=2) + "\n")
                partial.replace(index)
        if dashboard.poll() is not None:
            raise RuntimeError("Dashboard exited. Check whether the port is already in use.")
        for gid, game in games.items():
            if game["date"] != day.isoformat() or game["complete"] or not game.get("tip"):
                continue
            tip = datetime.fromisoformat(game["tip"].replace("Z", "+00:00"))
            if day != initial_day and now < tip - timedelta(minutes=45):
                continue
            if gid in workers:
                process, retry_after = workers[gid]
                if process.poll() is None or time.monotonic() < retry_after:
                    continue
            path = index.parent / game["log"]
            if any(row.get("status") == "final" for row in read_records(path)):
                continue
            command = [sys.executable, "-u", "live.py", "forecast", "--model", str(model),
                       "--game-id", gid, "--paths", "1024", "--rolling-elo", "--espn-pregame-prior", "--spread-anchor", "--watch",
                       "--log", str(path), "--feed-log", str(index.parent / f"espn_feed_{gid}.jsonl.gz"),
                       "--kalshi-ticker", game["kalshi_ticker"]]
            caffeinate = shutil.which("caffeinate")
            if caffeinate:
                command = [caffeinate, "-i", *command]
            with (index.parent / f"watcher_{gid}.log").open("a") as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            children[gid] = process
            workers[gid] = (process, time.monotonic() + 60)
            print(f"Recording {game['game']} to {path}", flush=True)
        if args.once and last_day == initial_day:
            today = [g for g in games.values() if g["date"] == day.isoformat()]
            if all(g["complete"] or any(r.get("status") == "final"
                                       for r in read_records(index.parent / g["log"])) for g in today):
                print("All games finished. Dashboard remains available.", flush=True)
                dashboard.wait()
                return
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, default=2027)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--once", action="store_true", help="Record today's slate only.")
    args = parser.parse_args()
    with Path("results/.live_slate.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        children = {}
        try:
            run(args, children)
        except KeyboardInterrupt:
            pass
        finally:
            for process in children.values():
                if process.poll() is None:
                    process.terminate()


if __name__ == "__main__":
    main()
