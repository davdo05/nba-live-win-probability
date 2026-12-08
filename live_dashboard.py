"""Serve a local, read-only view of one game's prediction log."""
import argparse
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit


def read_records(filename):
    try:
        data = filename.read_bytes()
    except FileNotFoundError:
        return []
    # The watcher may be appending the final line during this read.
    return [json.loads(line) for line in data.split(b"\n")[:-1] if line.strip()]


def add_archived_market(records, path):
    with path.open(newline="") as file:
        prices = {(row["play_id"], row["observed_at"]): float(row["kalshi_probability"])
                  for row in csv.DictReader(file)}
    for row in records:
        key = (row.get("play_id"), row.get("observed_at"))
        if key in prices:
            row["kalshi_probability"] = prices[key]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, nargs="?")
    parser.add_argument("--slate", type=Path, help="Game index maintained by the live recorder.")
    parser.add_argument("--game", default="NBA win probability")
    parser.add_argument("--home", default="Home team")
    parser.add_argument("--away", default="Away team")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if bool(args.log) == bool(args.slate):
        parser.error("Supply either a game log or --slate.")
    page = Path(__file__).with_name("live_dashboard.html")

    class Dashboard(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/":
                self.send_data(page.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/predictions":
                try:
                    if args.slate:
                        games = json.loads(args.slate.read_text())
                        selected = parse_qs(url.query).get("game", [""])[0]
                        game = games.get(selected) if selected else next(iter(games.values()), None)
                        if not game:
                            self.send_error(404, "Game is not in the slate")
                            return
                        payload = {**game, "games": [{k: item[k] for k in ("id", "date", "game")}
                                                     for item in games.values()],
                                   "records": read_records(args.slate.parent / game["log"])}
                        if game.get("market_archive"):
                            add_archived_market(payload["records"], args.slate.parent / game["market_archive"])
                    else:
                        payload = {"game": args.game, "home": args.home, "away": args.away,
                                   "records": read_records(args.log)}
                except (OSError, ValueError):
                    self.send_error(500, "Could not read the prediction log")
                    return
                self.send_data(json.dumps(payload).encode(), "application/json")
            else:
                self.send_error(404)

        def send_data(self, data, content_type):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", args.port), Dashboard) as server:
        print(f"Dashboard: http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
