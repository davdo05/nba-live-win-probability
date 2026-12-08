# NBA win-probability model

## Live forecast

1. `espn.py` fetches an ESPN game summary using the game ID. `live.py` orders the observed plays and builds the latest score, clock, possession, and player state.
2. `improve.py` builds features for the direct logistic forecast. `shooting.py` and `sequence_model.py` update player shooting form from prior attempts and estimate the two teams' current form.
3. `possession.py` runs semi-Markov simulations, drawing both points and time used per possession. The current configuration uses 1,024 paths and blends the simulation with the direct forecast.
4. `live.py` prints the home win probability and appends timestamped records to a JSONL file. `score_live.py` compares those forecasts with ESPN's on matched plays captured before the final.

The trained model for the 2026–27 season is at `results/live_regulation_2027.joblib`. See [Start the live predictor](live-setup.md) for setup, game capture, and scoring.

## Training and research

- `data.py`, `archive.py`, and `regulation_archive.py` build historical shooting, possession, and checkpoint data from play-by-play.
- `regulation.py` trains and evaluates the full-game model. `evaluate.py` computes log loss, Brier scores, and paired game-level intervals.
- `recursive_optimize.py` and the experiment scripts run historical comparisons. `results/optimization_ledger.json` records the optimization trials.
- `test_models.py` covers core model and scoring behavior. The [research paper](research-paper.pdf) describes the methods, results, and outstanding live benchmark.
