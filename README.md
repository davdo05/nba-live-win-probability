# NBA Live Win Probability

An NBA play-by-play system that estimates the home team's probability of winning after each observed play. The project processed **14.3 million events from 31,351 completed games** across 26 season files.

## Model

- **Game-state baseline.** Regularized logistic regression uses score margin scaled by the square root of time remaining, inferred possession, and pregame team strength.
- **Bayesian shooting form.** Empirical Bayes shrinks each player's shot-zone make rate toward the league average. A sequential, mean-reverting filter updates shooting form after observed attempts. Shot usage and observed substitutions determine how much each player contributes to the team's current form.
- **Semi-Markov simulation.** The simulator jointly samples points and possession duration from quarter-dependent transition distributions. It runs 1,024 paths and blends its win estimate with the logistic forecast, using 25% simulation weight in quarters 1–3 and 10% in quarter 4.
- **Live evaluation.** The watcher freezes rolling Elo using completed games from earlier dates and records a preseason-Elo control on the same inputs. It logs timestamps and displays both model forecasts, ESPN's forecast, and Kalshi's bid–ask midpoint.

## Results

Lower is better. Each row compares all three forecasts on the same plays.

| Evaluation | Games | Plays | Model log loss | ESPN log loss | Kalshi log loss | Model Brier | ESPN Brier | Kalshi Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical, all quarters | 1,717 | 14,750 | **0.41029** | 0.41756 | 0.41238 | **0.13680** | 0.13942 | 0.13735 |
| Historical, fourth quarter | 1,687 | 4,840 | **0.21403** | 0.21758 | 0.22558 | **0.06818** | 0.06927 | 0.07132 |
| Live pilot, Warriors–Pelicans | 1 | 132 | 0.65794 | **0.51658** | 0.51982 | 0.22499 | **0.16615** | 0.16741 |

The historical model used archived pregame spreads and matched Kalshi's last completed one-minute quote interval to each play timestamp. The paired, game-level 95% interval for model minus Kalshi log loss was **−0.00529 to +0.00150** overall and **−0.01558 to −0.00690** in the fourth quarter. The initial live pilot used frozen preseason Elo. [Historical benchmark](results/kalshi_full_1024_archive_evaluation.json) · [Live pilot](results/prospective_401937106_kalshi_score.json)

In a separate pregame-input ablation across **1,711 games and 14,696 plays**, rolling Elo reduced log loss from **0.44154 to 0.42660** and Brier score from **0.14943 to 0.14323** versus preseason Elo. The paired 95% log-loss interval was **−0.01911 to −0.00983**. [Elo backtest](results/pregame_hybrid_evaluation.json) · [Read the research paper](docs/research-paper.md)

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
