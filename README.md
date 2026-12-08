# NBA Live Win Probability

An NBA play-by-play forecaster that blends a game-state model with Bayesian shooting-form updates and a semi-Markov possession simulation. The live dashboard compares rolling Elo, preseason Elo, ESPN, and Kalshi.

## Results

The 1,024-path model scored **0.41029 log loss** across 14,750 historical matches, versus Kalshi's 0.41238 and ESPN's 0.41756. The paired 95% interval against Kalshi included zero overall. Fourth-quarter log loss was **0.21403** versus Kalshi's 0.22558 and ESPN's 0.21758. The archived-spread backtest and the live Elo configuration use different pregame inputs.

In the matched pregame-input backtest, rolling Elo improved log loss from 0.44154 to 0.42660 versus preseason Elo. See the [Kalshi benchmark](results/kalshi_full_1024_archive_evaluation.json), [Elo backtest](results/pregame_hybrid_evaluation.json), and [research paper](docs/research-paper.pdf).

## Run

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-live.txt
python -m unittest discover -q
python live_slate.py
```

Open [the local dashboard](http://127.0.0.1:8766/). The current bundle serves the 2026–27 season. The recorder needs public ESPN and Kalshi feed access. See [live setup](docs/live-setup.md), [architecture](docs/architecture.md), and the [experiment notes](docs/experiments.md).

The repository includes trained model bundles, derived forecasts, benchmark results, and the live recording snapshot. Downloaded third-party archives and caches can be rebuilt using the experiment notes. New local recordings stay in `results/` until explicitly staged.
