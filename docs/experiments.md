# NBA win probability with in-game shooting updates

Can the way a player has shot tonight improve forecasts of his next attempt and the team's chance of winning? This prototype evaluates forecasts made immediately after observed plays near six, three, and one minute remaining in the fourth quarter. The input is historical play-by-play replayed in event order.

## Run the backtest

From this directory, install the Python dependencies and download the SportsDataverse season files. The season filenames use the ending year.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p .data
for season in 2024 2025 2026; do
  curl --fail --location --output ".data/play_by_play_${season}.parquet" \
    "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_pbp/play_by_play_${season}.parquet"
done
python -m unittest -v
python espn.py --season 2026 --games 160
python evaluate.py --paths 1024
```

The ESPN command supplies an optional external comparison. The backtest saves `results/evaluation.json` and `results/forecast_snapshots.csv`. The CSV preserves the exact event ID, score, clock, forecasts, and eventual outcome for each checkpoint.

## Model and experiment

- **Shot quality.** Regularized logistic regression estimates the probability of a field goal using the shooter, shot type, two versus three points, and distance where available. Player coefficients shrink toward zero, giving uncommon shooters a sensible starting estimate. Training uses 2023–24 games.
- **Bayesian form.** A discretized, mean-reverting latent log-odds process updates from completed attempts. A longer gap between attempts shrinks the adjustment back toward the historical estimate. A forecast for the current shot uses only earlier outcomes. Hyperparameters are selected on 2024–25 next-shot log loss, with the static predictor as the reference.
- **Possession simulation.** A joint empirical distribution samples points and elapsed seconds together. It conditions on remaining time and the offense's score margin. Pregame Elo shifts expected scoring, and a recency- and usage-weighted summary of shooter form optionally adjusts the scoring distribution. The simulation restarts tied games in overtime. Static and updated simulations share a random seed at each checkpoint to reduce noise in the comparison.
- **Forecast evaluation.** The simulator and histogram gradient boosting baseline use 2023–24 and 2024–25 games. Evaluation uses completed regular-season games from 2025–26. ESPN forecasts are joined by exact play ID and independently checked against the period, clock, and score. Paired intervals resample games so that the same game's forecasts stay together.

## First held-out results

| Evaluation | Reference log loss | Updated model log loss | Paired 95% interval for the difference |
| --- | ---: | ---: | ---: |
| Next shot across 220,288 attempts | 0.63290 | 0.63232 | −0.00068 to −0.00049 |
| Game winner vs. static simulator across 1,230 games | 0.20494 | 0.20492 | −0.00104 to +0.00099 |
| Game winner vs. ESPN across 160 matched games | 0.18882 | 0.18844 | −0.01057 to +0.00966 |

The update improved next-shot predictions by a small amount. Its effect on game-winner forecasts is unresolved. ESPN's Brier score on the matched set was 0.06004, compared with 0.06034 for the updated simulator. The intervals use equal game weights. The next-shot point scores shown in the table weight attempts equally.

## Scope

The event feed provides shooter identity for recorded attempts and enough evidence to approximate the team in possession. The prototype uses recent shooter usage as a proxy for future involvement. It assumes alternating future team possessions, estimates durations in buckets, and uses a fixed conversion from shooter form to the team scoring distribution. Public play-by-play has limited coverage of live ball-handler identity, defensive contests, and lineup state. A production version would need verified possession reconstruction and an event feed with measured latency.

The ESPN comparison uses archived values on sampled games. Each paired forecast is evaluated against the actual winner. These results do not establish performance against the NBA's Leverage model.

## Improvement rounds

Each round freezes a candidate before opening its comparison set. The candidate uses only play-by-play and pregame information. Archived ESPN forecasts are scored at the same plays near six, three, and one minute remaining. The primary comparison averages log-loss differences within each game and bootstraps whole games. Round 1 uses a two-sided alpha of 0.025 and round 2 uses 0.0125 so that trying additional rounds does not give every candidate a fresh 5% chance of a false win.

### Round 1 · Score margin and time

**What changed.** Use a score margin scaled by the square root of time remaining, then fit a regularized logistic model with possession, pregame point spread, and recent play context. The square-root scaling comes from [Stern's Brownian-motion model](https://doi.org/10.1080/01621459.1994.10476851). The use of possession and pregame strength follows [NBA end-of-game decision-making](https://doi.org/10.3233/JSA-180231).

**Result.** On 946 matched plays from 321 games in October–December 2026, the frozen model scored 0.18797 log loss and 0.05919 Brier versus ESPN's 0.19167 and 0.05979. The 95% paired game-level interval was −0.01067 to +0.00222. The result is promising and inconclusive.

**Next round.** Test a Student-t model for the distribution of the remaining score, with a scale that changes with game state. Choose its blend weight using earlier games, then freeze it before scoring the separate 2022–23 season.

### Round 2 · Predict the distribution of the final margin

**What changed.** Estimate how much the margin will change between the current play and the end of the game. Fit a Student-t distribution with a scale that depends on remaining time and the current lead. This lets the model represent larger-than-usual scoring swings. The score-process idea follows Stern. The Student-t distribution, state-dependent scale, and blend are adaptations for this project. On the 2021–22 development season, a 75% distribution and 25% logistic blend lowered log loss from 0.21890 to 0.21713.

**Result.** On 3,664 exactly matched plays from 1,228 previously unused 2022–23 games, the frozen blend scored 0.24113 log loss and 0.07575 Brier versus ESPN's 0.24520 and 0.07689. The paired game-level log-loss difference was −0.00409 with a 95% interval of −0.00665 to −0.00158. Its stricter round-specific interval was −0.00734 to −0.00089. The backtest excludes checkpoints with no observed play within the preceding 30 game-clock seconds.

**Follow-up.** The win applies to archived ESPN forecasts at the specified fourth-quarter checkpoints. A prospective comparison would freeze the final-margin model for the next available block of new games and log both forecasts as events arrive.

To reproduce these rounds, download the additional season archives using the same URL pattern. Round 1 uses 2024–2027, and round 2 uses 2020–2023. The scripts write a hash of the frozen candidate before scoring ESPN. Pass a new output directory to reproduce an already completed benchmark.

```sh
python espn.py --season 2027 --games 400
python improve.py develop
python improve.py confirm
python espn.py --season 2023 --games 1300
python round2.py develop
python round2.py confirm
```

### Bayesian and Markov integration

`python combined.py` reuses the prototype's paired simulations from `python evaluate.py` and blends each at 25% with the stronger score-distribution method. On the previously inspected 2025–26 development games, log loss was 0.20141 for the score model, 0.20178 with the semi-Markov simulator, and 0.20182 with the simulator and Bayesian update. Both paired intervals overlap zero. This experiment uses an already inspected season and is separate from the round 2 confirmation. The next model change is to estimate future shooter selection from lineups and shot usage.

### Expanded Bayesian and semi-Markov experiments

The SportsDataverse archive provides all 26 published ending-year files from 2002 through the partial 2027 season. Preparation retained 31,351 completed regular-season, postseason, play-in, and Cup games, with 14,325,822 events and 5,259,756 modeled field-goal attempts. The first and current archives contain partial seasons. Season-specific fits use only earlier seasons, with older observations receiving less weight in the shooting and possession models.

1. **Substitution-aware Bayesian form.** Start with an empirical Bayes shooting prior that shrinks a player's shot-zone rate toward the historical league rate. Update a mean-reverting form estimate sequentially. Weight the team's form by recent and historical shot usage, masking players with an observed substitution out. Player availability remains an estimate because the archive cannot verify the full lineup at every play. The continuous-time form model adapts [Mews and Ötting](https://doi.org/10.1007/s10182-021-00410-y).
2. **Semi-Markov future possessions.** Draw points and elapsed time jointly from empirical distributions, conditioned on game clock and margin. The draws respond to the Bayesian update and expire at regulation or overtime boundaries. The possession modeling approach builds on [Vračar, Štrumbelj, and Kononenko](https://doi.org/10.1016/j.eswa.2015.09.004).
3. **Walk-forward selection.** Compare recent-shot weighting with substitution-aware weighting and four blend weights on 2016–17 and 2017–18. The best validation result gives the substitution-aware simulator 50% weight. On previously unused 2018–19 games it scored **0.23049** log loss versus ESPN's **0.23476** across 1,227 games. The paired interval of −0.00895 to +0.00029 includes zero.
4. **Form calibration.** Compare nine form settings on pre-2019 shot forecasts. The static prior placed first. A nonzero form scale of 0.05 with a 120-second half-life was effectively tied and is the version carried into the next experiment. Keeping this small update preserves the statistical hypothesis without assuming that players reliably get hot.

The recalibrated model scored 0.25711 versus ESPN's 0.25940 on 1,054 matched games in 2019–20. The paired interval was −0.00724 to +0.00245. On the previously inspected 2026–27 sample ending December 5, it scored 0.18663 versus 0.19167 for ESPN, with a nominal paired interval of −0.01079 to −0.00130. The latter comparison is exploratory because this game sample was examined earlier.

Pooling the fixed substitution-aware policy across the four matched archives ending in 2019, 2023, 2026, and 2027 gives **0.22811 versus ESPN's 0.23195** log loss and **0.07214 versus 0.07312** Brier on 8,740 plays from 2,936 games. The game-weighted log-loss difference is −0.00397 with a 95% paired interval of −0.00660 to −0.00150. This is a retrospective aggregation. The isolated Bayesian player-form increment across the four complete evaluation cohorts was near zero. The semi-Markov simulator supplies a clearer contribution than the player-form adjustment.

```sh
python archive.py
python espn.py --season 2019 --games 1300
python sequence_model.py --paths 512
python calibrate_form.py develop
python calibrate_form.py forecast
python espn.py --season 2020 --games 1200
python calibrate_form.py confirm
python pace.py --paths 256
python espn.py --season 2021 --games 1200
python pace.py --paths 256 --confirm
```

The pace experiment uses a [Gamma–Poisson update](https://doi.org/10.1080/10691898.2020.1847008) to estimate possession rate from observed possession changes and elapsed time. It applies that estimate to simulated possession lengths and compares four strengths of the correction on the older development seasons. Development selected a 0.35 exponent on the estimated pace ratio. The correction lowered development log loss from 0.23489 to 0.23464 using shared random draws.

On the separate 2020–21 comparison, the pace candidate scored **0.22223 versus ESPN's 0.22629** log loss and **0.06983 versus 0.07093** Brier on 3,220 exact states in 1,080 games. The paired 95% log-loss interval was −0.00765 to −0.00041. The change from the same candidate with pace disabled was +0.00023 across all 1,171 playable games. Its interval contains zero, so this comparison does not establish that the pace adjustment itself improves predictions.

**NBA benchmark provenance.** NBA Blueprint publishes Leverage and shot-difficulty summaries. Its public documentation and game example leave the underlying play-level win probabilities undisclosed. The NBA Stats `WinProbabilityPBP` client reports upstream errors, and direct checks on an older and a current game timed out. An NBA comparison needs verified production forecasts, plus an ESPN-to-NBA game and play crosswalk when identifiers differ. The `benchmark.py` command scores externally supplied, crosswalked forecasts with producer, model, and source metadata. It matches exact play ID, period, clock, and score. [NBA Blueprint example](https://www.nba.com/inside-the-game/blueprint/0022600292) · [NBA Stats endpoint guide](https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoint_guide.md)

The NBA Blueprint browser view exposes shot difficulty and cumulative player Leverage values. A third-party completed-game probability feed documents no producer or model provenance for its probability values. Both routes leave the NBA production comparison open. [NBA Blueprint game view](https://www.nba.com/inside-the-game/blueprint/0022600292) · [Third-party feed documentation](https://nba.balldontlie.io/#win-probabilities)

## Live feed and prospective evaluation

`live.py` freezes the substitution-aware Bayesian semi-Markov model before the requested season. The play-by-play is fetched from the ESPN game-summary feed. The forecast uses only the prefix up to the requested play. It uses the same 50% simulator weight as the fixed model in the expanded archive experiments. The production path currently forecasts the fourth quarter and overtime. An optional pregame home advantage takes a home-favored spread as a positive number. Otherwise the model falls back to preseason Elo from its frozen bundle, and never reads in-game odds.

```sh
python live.py train --season 2027 --model results/live_2027.joblib
python live.py forecast --model results/live_2027.joblib \
  --game-id 401910059 --through 401910059564
python live.py forecast --model results/live_2027.joblib \
  --game-id GAME_ID --watch --log results/prospective.jsonl
python score_live.py results/prospective.jsonl --output results/prospective_score.json
```

The watch command polls ESPN every 20 seconds by default and exits after a final result. The log records the exact state, the forecast time, any matched ESPN probability, and the frozen model's SHA-256. The evaluator excludes replay records and observations at or after the first recorded final result. It uses only exact state matches observed before the final. The archived replay validation checked 18 exact states from 18 games across the six-, three-, and one-minute checkpoints. Removing all later events produced identical forecasts for each state. This verifies the feed and event timing, while the prospective scores require games recorded as they happen.

### All four quarters

`regulation_archive.py` prepares 281,774 checkpoints and 5,739,484 estimated possession transitions from the same 26-season archive. The full-game model samples points and duration from a separate distribution for each quarter, carries the Bayesian player-form estimate forward, and follows NBA rules for who opens the next quarter when the feed identifies the opening tip. Overtime uses the fourth-quarter distribution and begins with a simulated jump ball. The model estimates possession from the event feed and treats a possession that runs past the horn as unscored. [NBA Rule 6](https://official.nba.com/rule-no-6-putting-ball-in-play-live-dead-ball/)

```sh
python regulation_archive.py
python regulation.py develop --paths 256
python espn.py --season 2022 --games 1300
python regulation.py confirm --paths 256
python regulation.py serve-bundle --year 2027
python live.py forecast --model results/live_regulation_2027.joblib --game-id GAME_ID
```

Development chooses separate simulator weights for the first three quarters and the fourth. The full-game comparison uses nine predeclared clock checkpoints per game. The older `live_2027.joblib` bundle remains the fourth-quarter-only model. The regulation bundle works with the same watch and evaluation commands.

On 10,953 exact play matches from 1,230 games in 2021–22, the full-game model scored **0.42532 versus ESPN's 0.43312** log loss and **0.14167 versus 0.14497** Brier. The game-weighted log-loss difference was −0.00768 with a paired 95% interval of −0.01397 to −0.00155. The fourth-quarter log-loss difference on its own had a paired interval of −0.00836 to +0.00108. A separate replay checked nine states across all four quarters and reproduced every forecast after removing all later events.

On the separate 2023–24 holdout, using training data through 2022–23, the model scored **0.39936 versus ESPN's 0.40930** log loss and **0.13129 versus 0.13512** Brier across 11,006 exact states from 1,231 games. The paired game-level log-loss interval was −0.01557 to −0.00437. The early-game interval was −0.01982 to −0.00562, and the fourth-quarter interval was −0.00893 to −0.00025.

### Fourth-quarter score distribution experiment

`endgame.py` tests whether a Student-t distribution for the remaining score differential adds information to the full-game model. Its mean includes pending free throws identified in play-by-play. Its scale depends on clock and score margin. Development seasons were 2016–17 and 2017–18. The preselected winner assigned the Student-t component zero weight. The runner also reports the strongest positive-weight trial from those development seasons on the separate 2023–24 ESPN sample. [Stern's clock and score model](https://doi.org/10.1080/01621459.1994.10476851)

```sh
python endgame.py develop --paths 256
python espn.py --season 2024 --games 1300
python endgame.py confirm --paths 256
```

On 3,665 matched fourth-quarter plays from 1,231 games in 2023–24, the selected model scored **0.20549 versus ESPN's 0.20997** log loss and **0.06465 versus 0.06580** Brier. The game-weighted log-loss difference was −0.00442 with a paired 95% interval of −0.00888 to −0.00017. The version with Student-t weight scored 0.20535 log loss and 0.06467 Brier. Its paired log-loss improvement over the selected model was inconclusive (95% interval −0.00070 to +0.00040), so the live bundle keeps the development-selected weights.

## Compare with Kalshi

`kalshi_benchmark.py` matches settled NBA home-win contracts to games by Eastern date and team codes, and checks the contract outcome against the archived game result. It uses the midpoint of the closing bid and ask from the last one-minute interval that ended by the ESPN play timestamp. It discards intervals more than 90 seconds old and verifies each play's ID, period, clock and score. The report compares log loss and Brier score on common plays and uses whole-game bootstrap intervals. This is an archived forecast comparison. ESPN's archived play timestamps do not measure when a live watcher received the data.

```sh
python kalshi_benchmark.py --panel full --paths 1024 --all-seasons
python kalshi_benchmark.py --panel late
```

The full-game command uses the 1,024-path 2026–27 forecast cache and fits historical models using earlier seasons only. The late-game panel evaluates the older 512-path fourth-quarter model. The two panels overlap and should be read separately. The command caches public market data and writes season coverage and paired scores to `results/kalshi_*`. [Kalshi market candles](https://docs.kalshi.com/api-reference/market/get-market-candlesticks) · [Kalshi historical candles](https://docs.kalshi.com/api-reference/historical/get-historical-market-candlesticks)

## Research sources

- [Mews and Ötting, continuous-time player form](https://doi.org/10.1007/s10182-021-00410-y)
- [Calvo, Armero, and Spezia, Bayesian hidden Markov models for team shooting](https://doi.org/10.1007/s00180-024-01560-8)
- [Vračar, Štrumbelj, and Kononenko, contextual Markov play-by-play models](https://doi.org/10.1016/j.eswa.2015.09.004)
- [Maddox, Sides, and Harvill, live NBA forecasts and the ESPN benchmark](https://arxiv.org/html/2207.05114)
- [SportsDataverse NBA play-by-play archive](https://hoopr.sportsdataverse.org/reference/load_nba_pbp.html)
