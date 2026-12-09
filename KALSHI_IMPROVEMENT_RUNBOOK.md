# Runbook for improving live NBA forecasts against Kalshi

## Objective and scope

Run an iterative research loop until a frozen candidate demonstrates lower log loss and lower Brier score than Kalshi on both a fresh historical holdout and a prospective live holdout. Also score ESPN live, the current ESPN output anchor, and the possession-level anchor on the same observations. ESPN is a secondary benchmark. Use local CPU and keep the research local. This task has an explicit no-publish instruction. Do not push commits, open PRs, publish files, or place trades.

Treat the historical and live requirements as two separate gates. Historical scoring can tell us which version deserves a live test. Only forecasts captured before the result can satisfy the live gate. Continue with useful work while data is available. If a fair holdout has not accumulated or the data feed is blocked, record the blocker and the next runnable action. Never substitute a reused holdout, replay, or smoke test for a gate.

## Starting point

The live default is the ESPN output anchor. It adjusts the blended rolling-Elo forecast in log odds toward the pregame Matchup Predictor and fades the adjustment over regulation. The candidate already built for historical replay uses ESPN's prior to infer an effective team-strength edge, which feeds both the direct model and the possession simulator.

The fixed historical baseline covers 14,612 checkpoints in 1,701 games, with archived ESPN BPI records. Treat the entire panel as development because we have inspected it repeatedly.

| Forecast | Log loss | Brier |
| --- | ---: | ---: |
| Possession-level anchor | 0.41403 | 0.13824 |
| Current output anchor | 0.41539 | 0.13876 |
| Standalone rolling Elo | 0.42778 | 0.14370 |
| ESPN live | 0.41845 | 0.13979 |
| Kalshi | 0.41343 | 0.13779 |

The game-weighted candidate-minus-Kalshi log-loss estimate was +0.00047 with a 95% interval of [−0.00446, +0.00582]. All 1,701 archived BPI records had modification timestamps after scheduled tipoff. Treat them as retrospective inputs. The exact pre-tip value differed from the archive in one of the two live examples checked. In that live test the current output anchor trailed both benchmarks, and the Memphis sample consisted almost entirely of fourth-quarter plays.

Primary references in this project are `POSSESSION_ANCHOR_TEST.md`, `possession_anchor_benchmark.py`, `results/possession_anchor_evaluation.json`, `pregame_prior.py`, `live.py`, `live_slate.py`, `score_live.py`, and `kalshi_benchmark.py`. The working directory is `/Users/davidanhdo/Documents/ChatGPT/Jobs/nba-win-probability`.

## Set up and verify the baseline

1. Read the files above and inspect the working tree. Preserve user edits, existing watchers and dashboards, original captures, and model files. Use an isolated output directory under `results/` for each research run. Keep downloaded data in `.data/` and use existing caches first.
2. Use the project Python environment and the packages in `requirements-live.txt`. If PyArrow is missing on this Mac and `/private/tmp/codex-nba-deps` still exists, it was the working fallback on earlier runs. Set `PYTHONPATH=/private/tmp/codex-nba-deps` for those commands. Run `python3 -m unittest test_models`.
3. Read the existing full-run JSON and reproduce a small sample before spending time on a full replay. Use the fixed seeds and report the exact cache versions. A smoke run verifies plumbing. Do not use its score to choose a model.

```bash
python3 possession_anchor_benchmark.py --season 2027 --max-games 3 \
  --paths 64 --opening-paths 256 \
  --output results/kalshi_search/baseline_smoke.json
```

The full historical benchmark uses 1,024 paths per in-game checkpoint and 4,096 for the opening grid. Use 64–256 paths for debugging or early screening, then rerun finalists at the fixed full resolution. Cache features and simulations by data identity, season, configuration, path count, and seed. Use common random numbers for fair simulation comparisons.

## Freeze the comparison before experimenting

- Record date ranges, game eligibility, checkpoint policy, feature availability, data sources, market timestamp rules, primary metric, and pass criteria in a local manifest. Freeze game IDs and eligibility rules before inspecting scores. Use exact event IDs and game state checks for archived matches. Orient all probabilities to the same home team, and confirm game labels against the final scoreboard or competition header.
- Use chronological development folds. Fit from earlier games only, then validate on later games. Keep full games together. Fit feature weights, calibrators, and simulation parameters on the training side of each fold. Use final scores solely as targets, never as a forecast input.
- Keep a later, uninspected historical panel for one confirmation pass. Search available historical data for previously unevaluated games, then audit actual pregame snapshots and market coverage. Exclude games from the confirmatory historical panel if the candidate requires an input whose vintage cannot be demonstrated. The old 1,701-game sample and earlier logged live games are available for development and diagnostics.
- For each confirmatory test, freeze one candidate, an evaluation window, and market eligibility before looking at results. Estimate the number of games needed from development-game paired differences and the improvement that the project considers worthwhile. Have a fixed analysis point and avoid rescoring the holdout repeatedly. If a candidate fails, use its results for development only after closing the test, and acquire a fresh holdout for the next confirmation.
- Keep Kalshi out of model inputs. A candidate can use an independently sourced sportsbook pre-tip spread, with its source and observation time recorded. Do not use closing or revised files when you cannot establish that the value was available before tip.

## Improvement loop

In each iteration, run the baseline and one candidate on the same observations. Screen locally before using the full run. Prefer a clear change with a plausible failure mode over a broad parameter sweep.

| Order | Candidate to test | What to test and record |
| --- | --- | --- |
| 1 | ESPN BPI plus an independent pre-tip spread | Use positive points for home advantage. Convert the spread to a win probability using a calibration learned only from earlier games. Blend its log odds with BPI using a weight selected in chronological development, then map the result to the effective team-strength edge. Compare against BPI alone and a spread-only variant on the same games. Evaluate the live fallback when the spread is missing and report both common-case and full eligible coverage. |
| 2 | Better use of the anchor by game state | Test whether the anchor should influence rate and uncertainty differently as possessions disappear. Use simple, regularized alternatives and compare against the fixed current output anchor and the existing possession anchor. Record the assumed probability mechanism and test opening calibration, midgame deficits, and late deficits separately. |
| 3 | Late-game scoring and possession counts | Add team fouls and the bonus from events already received. Test possession duration conditional on score and time, then intentional fouling and free-throw sequences near the end. Add these one at a time. Compare fourth-quarter margins of 8–15 points and closer endings, with checks on real comebacks as well as games the leader won. |
| 4 | Lineups and player availability | Use pre-tip availability and in-game substitutions, foul-outs, and exits only if reliably timestamped. Fit partial-pooling player impact from earlier games and use replacement minutes to shift offense and defense. Test the feature against the same set of games, then evaluate missing-data fallback. |
| 5 | Calibration or combinations | If reliable out-of-fold residuals remain, fit regularized calibration by time remaining and score margin on development folds. Combine only changes that improved independently or have a clear interaction worth testing. Check that improvements survive a later fold and broader coverage. |

Keep each iteration small enough to inspect. If its input data cannot be trusted, move to the next feasible change and record why. For every completed pass, append an entry to `results/kalshi_search/ledger.jsonl` and post a short update:

- What changed, which files and configuration produced it, and which probability or statistics idea it uses.
- Whether the method came from a paper, with the source and adaptation, or was our own test. Keep source attribution separate from evidence that the feature helps.
- Which games and plays were matched, missingness, log loss and Brier for all forecasts, paired differences, and the most informative game-state splits.
- Whether to discard it, retain it for development, or freeze it for confirmation. State exactly what remains to run next.

## Shadow live setup

1. Add a shadow mode to the existing watcher. Feed the current output anchor, the possession anchor, and one frozen challenger the same observed ESPN payload. Capture the raw pre-tip BPI and any independent spread before tip with source, UTC receipt timestamp, and fallback reason. Log model configuration and bundle fingerprints. Use an append-only shadow log or versioned fields so the existing dashboard and records remain usable.
2. Run a raw-feed replay to verify that the shadow mode can start, log finite forecasts, recover the pre-tip prior after restart, and score the same plays offline. Run it alongside the primary model, then verify one real capture before opening the confirmatory evaluation window. Keep tracking failures and recover automatically using bounded retries, for example with backoff on transient network errors.
3. At each decision point log the game ID, play ID, period, clock, score, ESPN feed receipt time, candidate forecast-ready time, scoring cutoff, Kalshi bid and ask, quote receipt and exchange timestamp if available, and the ESPN live forecast for that exact play. Log all times in UTC. Persist outcomes separately using the official final score. Keep quotes and probabilities available for later verification.
4. Use a predeclared common decision cutoff. Each probability must already have been available by that cutoff. Pair our first eligible prediction for a state with the corresponding ESPN play and the latest Kalshi quote available by the cutoff. Use a predeclared quote-age limit and a stricter sensitivity analysis. When exchange timestamps are unavailable, describe time using our observation timestamps. Never backfill a model input or use a market quote first seen after the cutoff. Validate team orientation, contract status, and bid/ask order. Record missing and excluded quotes, spread widths, prediction latency, and coverage by game and quarter.
5. Extend the scorer to evaluate all forecasts on the intersection of eligible states. Report eligible game coverage and any systematic differences in missingness. Store the first valid prediction for each game state in the evaluation dataset. Repeated polls are useful for diagnostics, but counting every poll would overweight quiet clock periods. A market can have a fresher play feed even if capture timestamps agree. Report timing limitations and sensitivity to stricter matches.

## Decision and completion

For each gate, save a local report with the following:

- Sample size in games and matched plays, date range, inclusion rate, and the fraction of missing or late benchmark observations.
- Play-weighted log loss and Brier, plus equal-game-weighted paired differences. Use natural logs and the project's log-loss clipping to [0.001, 0.999] for every model. For Brier use the mean squared probability error. Bootstrap whole games for confidence intervals on both paired metrics. Use candidate minus Kalshi, so negative values favor the challenger.
- Breakdown by quarter, time remaining, deficit band, and comeback outcome. Subgroups diagnose failure modes. The predeclared overall metrics determine the gate.
- Results for the same model identity and parameters on both the historical and live holdouts.

Declare a win only when both holdouts favor the frozen candidate on **both** metrics and the game-paired 95% intervals have upper bounds below zero. If only one metric clears the gate, the intervals cross zero, or the live window is still incomplete, report the exact status and continue the research loop without promoting the challenger. If results depend on stale or late quotes, altered coverage, or unverifiable pre-tip inputs, correct the evaluation before making a claim.

Store the final tables, configuration, matching protocol, and audit notes under `results/kalshi_search/`. A successfully completed model search produces reproducible results, a usable shadow runner, and two documented confirmations. Report an active run with its next decision point if it is still awaiting live games. Keep all work local until the user asks to publish.
