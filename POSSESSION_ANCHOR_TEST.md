# Test a possession-level ESPN anchor

The current model first predicts from rolling Elo, then adjusts the final log odds toward ESPN's pregame BPI. That adjustment fades linearly with remaining regulation time. This experiment asks whether it is better to put the same pregame information into the model's estimate of relative team strength before simulating the remaining possessions.

## Experiment

1. Use the frozen models trained on seasons strictly before each evaluation season. Preserve their fitted direct model, Bayesian shooting updates, Markov transitions, possession durations, quarter rules, and blend weights.
2. At 0–0, simulate games over a fixed grid of team-strength values. Each grid point produces a win probability from the existing direct and simulation blend. Fit a monotone curve to smooth sampling noise. Invert the curve to translate each ESPN pregame probability into an effective Elo edge. Report how often the grid clips an estimate.
3. Compare the current output adjustment with the possession-level candidate and standalone rolling Elo. The candidate uses the implied strength in the simulator's possession scoring distribution and in the direct score-and-clock model. The live score, clock, possession, and shooting-form inputs drive each forecast. The candidate applies no additional output adjustment.
4. Score all three variants, ESPN live, and Kalshi on identical archived play IDs. Compare log loss and Brier score overall, by season, by quarter, and by deficit. Use paired whole-game bootstrap intervals for log-loss differences. Negative differences favor the possession anchor. The report uses the project's existing log-loss clipping convention.

The historical replay reuses the existing archived market/ESPN panel and the project play-by-play caches. It recomputes both control and candidate paths with identical batching and seeds. The replay estimates can therefore differ slightly from single-play watcher forecasts. The archived BPI data can have modification timestamps after tipoff and may differ from the original pre-tip values. Those results are retrospective. The `captured` option requires a pregame feed capture for each game on this panel and typically has little or no coverage. It does not score a new live recording on its own.

## Run

Run from the project folder with the dependencies in `requirements-live.txt`. The full checkout needs the matched CSV in `results/`, the three historical 1,024-path forecast Parquets in `results/`, the ESPN game summaries in `.data/espn/`, and the play-by-play training caches in `.data/archive_v1/` and `.data/regulation_v1/`. Existing frozen bundles are reused where available. The benchmark does not require a paid API.

First run three games to verify input paths and check that five forecasts appear in the report. This is a wiring check.

```bash
python3 possession_anchor_benchmark.py --season 2027 --max-games 3 \
  --paths 64 --opening-paths 256 \
  --output results/possession_anchor_smoke.json
```

Then run the full historical comparison with fixed settings. Add `--fetch-bpi` if `.data/espn_pregame_predictor/` is empty.

```bash
python3 possession_anchor_benchmark.py \
  --output results/possession_anchor_evaluation.json
```

Full scoring recomputes the rolling-Elo and possession-anchor simulations for the matched plays. It uses local CPU. Reducing `--paths` makes an exploratory run cheaper, but use the fixed defaults for the report.

## Decide what to carry forward

Use the current output anchor as the primary comparison. A lower score than ESPN or Kalshi does not show that the new anchor helped if the output anchor scored better on those same plays. Review both metrics and the paired interval. Check the second- and third-quarter medium deficits and the fourth-quarter deficits before drawing a conclusion from the overall average.

The historical panel has already been inspected. If the new anchor improves both metrics there, freeze the settings before the next independent trial. Run it beside the current model on upcoming games, save the BPI value before tipoff, and compare at timestamp-matched plays. Score that prospective test before changing the dashboard's primary forecast. Run player-availability and pre-tip spread experiments separately so their effects are measurable.
