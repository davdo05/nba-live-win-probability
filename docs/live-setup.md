# Run the NBA live predictor

Extract the ZIP and open Terminal in the `nba-live-predictor` folder. The archive includes the Python source, the frozen 2026–27 model, and the research paper. You can start from the included model immediately after installing dependencies.

## Install once

Use Python 3.9–3.12. The frozen model was verified with Python 3.9 and the package versions below.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-live.txt
```

In a new terminal session, run `. .venv/bin/activate` again from this folder.

## Watch a game

Open an ESPN NBA game page and copy the number that follows `gameId/` in the URL. Start the watcher before tipoff and leave the computer awake. Replace the placeholder with the number you copied.

```bash
GAME_ID=PASTE_ESPN_GAME_ID_HERE
python live.py forecast --model results/live_regulation_2027.joblib \
  --game-id "$GAME_ID" --paths 1024 --watch \
  --log "results/prospective_${GAME_ID}.jsonl"
```

The watcher checks ESPN every 20 seconds, prints updates in Terminal, and appends them to the JSONL log. `home_probability` and `espn_probability` are probabilities of a home-team win. ESPN's value can be empty when the feed has yet to publish a forecast for the current play. The watcher stops when ESPN marks the game final. Keep one log per game and use a fresh filename for a separate recording.

For rolling Elo, run from the full project checkout and add `--rolling-elo`. Start it on the game's Eastern date. It loads the local season archive, applies ESPN finals from earlier Eastern dates, and freezes those ratings for the whole game. Use `--log "results/rolling_${GAME_ID}.jsonl"` to keep that test in its own log. Each rolling forecast records the ratings hash, cutoff date, and preseason-Elo forecast for the same play. After the final, the scorer reports rolling versus preseason Elo alongside the comparison with ESPN.

## Score the recording

After the watcher exits, run this in the same terminal.

```bash
python score_live.py "results/prospective_${GAME_ID}.jsonl" \
  --output "results/prospective_${GAME_ID}_score.json"
```

The scorer reports the number of matched plays, both models' log loss, and both Brier scores. Run it over several game logs to estimate uncertainty across games. The training scripts require historical data separately, as described in the README.
