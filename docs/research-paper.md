# Live NBA Win Probability with Bayesian Shooting Form and Semi-Markov Possessions

David Anh Do · December 7, 2026

[Download the PDF](https://github.com/davdo05/nba-live-win-probability/raw/refs/heads/main/docs/research-paper.pdf) · [LaTeX source](research-paper.tex)

The paper is reproduced below in page order.

## Motivation, data, and methods

![Page 1. Abstract, archive coverage, Bayesian player form, semi-Markov simulation, and evaluation protocol.](research-paper/page-1.png)

## Historical results

![Page 2. Historical ESPN comparisons, ablation results, and the fourth-quarter final-margin experiment.](research-paper/page-2.png)

## Recursive model search

![Page 3. Ten optimization experiments, including the Monte Carlo path-count comparison and player-zone prior sensitivity.](research-paper/page-3.png)

## Prospective validation

![Page 4. Replay checks, live feed sources, pilot protocol, and references.](research-paper/page-4.png)

## Live performance on December 10, 2026

The December 10, 2026 live slate covered 13 completed games and 1,557 matched game states. We scored the first eligible observation for each state when the ESPN and Kalshi captures were within five seconds. The forecasts were recorded during play. Each matched state contributes equally to the aggregate. Coverage varied by game.

Across all 13 games, our log loss and Brier score were **0.76553 / 0.25392**, versus **0.70997 / 0.23353** for ESPN and **0.68653 / 0.23334** for Kalshi. On the 1,127 matched states in the ten spread-model games, the respective scores were **0.97869 / 0.33169**, **0.91547 / 0.30731**, and **0.87592 / 0.30489**.

The watcher missed both the sportsbook spread and ESPN's pregame win probability for Raptors at Bucks and Trail Blazers at Mavericks, so both used rolling Elo. Thunder at Suns had an ESPN pregame probability and used the ESPN anchor after the watcher missed the spread. The other ten games used the pre-tip spread model.

Each score cell shows log loss / Brier score. Lower is better. LL and BS identify the metrics on which our forecast beat each benchmark, using the unrounded scores.

| Game | States | Our model | ESPN | Kalshi | Our wins vs. ESPN | Our wins vs. Kalshi |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Knicks at Hornets | 42 | 0.90346 / 0.34577 | 0.88666 / 0.33683 | 0.75337 / 0.29071 | -- | -- |
| Bulls at Magic | 43 | 0.56496 / 0.20686 | 0.55776 / 0.19408 | 0.58983 / 0.21705 | -- | LL, BS |
| Pacers at Wizards | 28 | 0.75704 / 0.27427 | 0.71521 / 0.25561 | 0.77327 / 0.28639 | -- | LL, BS |
| Pistons at 76ers | 17 | 0.00100092 / 0.00000016 | 0.00100050 / 0.00000100 | 0.00501254 / 0.00002500 | BS | LL, BS |
| Pelicans at Nets | 107 | 0.57601 / 0.20466 | 0.58721 / 0.20765 | 0.60752 / 0.21792 | LL, BS | LL, BS |
| Cavaliers at Heat | 73 | 0.00150 / 0.00000 | 0.00100 / 0.00000 | 0.00501 / 0.00003 | -- | LL, BS |
| Raptors at Bucks | 116 | 0.19127 / 0.03886 | 0.11964 / 0.01704 | 0.11751 / 0.01628 | -- | -- |
| Trail Blazers at Mavericks | 119 | 0.10500 / 0.02356 | 0.09158 / 0.02296 | 0.09145 / 0.01877 | -- | -- |
| Thunder at Suns | 195 | 0.27827 / 0.07298 | 0.25084 / 0.06446 | 0.29363 / 0.07989 | -- | LL, BS |
| Nuggets at Warriors | 198 | 0.32709 / 0.09962 | 0.31069 / 0.09550 | 0.33416 / 0.10514 | -- | LL, BS |
| Jazz at Lakers | 219 | 2.14370 / 0.71990 | 1.66812 / 0.58250 | 1.87149 / 0.64683 | -- | -- |
| Timberwolves at Kings | 214 | 1.91318 / 0.66474 | 2.09271 / 0.68642 | 1.63867 / 0.59174 | LL, BS | -- |
| Rockets at Clippers | 186 | 0.07601 / 0.00636 | 0.06928 / 0.00589 | 0.08793 / 0.00874 | -- | LL, BS |

The model beat ESPN on both metrics in two games and on Brier alone in one. It beat Kalshi on both metrics in eight games. Pelicans at Nets was the only game where it beat both benchmarks on both metrics. [Live scoring code](../score_live.py)
