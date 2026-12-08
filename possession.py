"""A possession-level simulator for fourth-quarter states."""
import numpy as np
import pandas as pd

DURATIONS = np.array([1, 4, 7, 10, 13, 16, 19, 22, 25, 30, 36, 45, 60])
POINTS = np.arange(7).repeat(len(DURATIONS))
SECONDS = np.tile(DURATIONS, 7)
TILTS = np.arange(-20, 21) * 0.05


def time_bin(seconds):
    return np.digitize(seconds, [25, 60, 180])


def margin_bin(margin):
    return np.digitize(margin, [-6, -2, 3, 7])


def take_elo(plays, teams=None):
    if teams is None:
        teams = {}
    rows = []
    for game in plays.groupby("game_id", sort=False).tail(1).sort_values(["game_date", "game_id"]).itertuples():
        home = teams.get(game.home_team_id, 1500.)
        away = teams.get(game.away_team_id, 1500.)
        edge = home - away + 60
        expected = 1 / (1 + 10 ** (-edge / 400))
        shift = 20 * (game.home_win - expected)
        teams[game.home_team_id], teams[game.away_team_id] = home + shift, away - shift
        rows.append((game.game_id, edge))
    return pd.Series(dict(rows), name="elo_edge")


def extract_trips(plays, elo, periods=(4,)):
    """Use offensive events and defensive rebounds as evidence of control."""
    kinds = plays.type_text.fillna("").str.lower()
    valid = plays.team_id.eq(plays.home_team_id) | plays.team_id.eq(plays.away_team_id)
    team_ft = kinds.str.contains("technical|flagrant", regex=True)
    anchor = (plays.shooting_play & ~team_ft) | kinds.str.contains("rebound|turnover", regex=True)
    events = plays.loc[valid & anchor & plays.period.isin(periods)].copy()
    new = (events.game_id.ne(events.game_id.shift()) | events.team_id.ne(events.team_id.shift())
           | events.period.ne(events.period.shift()))
    events["trip"] = new.cumsum()
    groups = events.groupby("trip", sort=False)
    first = groups.head(1).set_index("trip")
    last = groups.tail(1).set_index("trip")
    same_period = last.game_id.eq(last.game_id.shift()) & last.period.eq(last.period.shift())
    trip = pd.DataFrame({
        "seconds": last.clock.shift() - last.clock,
        "remaining": last.clock.shift(),
        "margin": last.margin.shift(),
        "points": (last.home_score - last.home_score.shift()).where(first.team_id.eq(first.home_team_id),
                   last.away_score - last.away_score.shift()),
        "home": first.team_id.eq(first.home_team_id),
        "elo_edge": first.game_id.map(elo),
        "period": first.period,
    })
    return trip.loc[same_period & trip.seconds.between(0, 60) & trip.points.between(0, 6)
                    & trip.remaining.gt(0)].copy()


class PossessionModel:
    def fit(self, trips):
        side = np.where(trips.home, 1, -1)
        times = time_bin(trips.remaining)
        margins = margin_bin(trips.margin * side)
        cells = times * 5 + margins
        duration = np.abs(trips.seconds.to_numpy()[:, None] - DURATIONS).argmin(axis=1)
        outcome = trips.points.to_numpy(dtype=int) * len(DURATIONS) + duration
        sample_weight = trips.get("sample_weight", pd.Series(1., index=trips.index)).to_numpy()
        global_count = np.bincount(outcome, weights=sample_weight, minlength=len(POINTS))
        odds = (global_count + 1.) / (global_count + 1.).sum()
        counts = np.full((20, len(POINTS)), 0.)
        np.add.at(counts, (cells, outcome), sample_weight)
        distributions = counts + 120 * odds
        distributions /= distributions.sum(axis=1, keepdims=True)
        expected = np.sum(distributions * POINTS, axis=1)
        relative_elo = (trips.elo_edge.to_numpy() * side / 400)
        self.elo_slope = float(np.sum(sample_weight * relative_elo * (trips.points - expected[cells])) /
                               (np.sum(sample_weight * relative_elo**2) + 300))
        # A lookup table retains the empirical association of duration and points.
        uniform = (np.arange(2048) + 0.5) / 2048
        self.lookup = np.empty((20, len(TILTS), len(uniform)), dtype=np.int16)
        for cell, base in enumerate(distributions):
            for index, tilt in enumerate(TILTS):
                weight = base * np.exp(tilt * POINTS)
                cumulative = np.cumsum(weight / weight.sum())
                cumulative[-1] = 1
                self.lookup[cell, index] = np.searchsorted(cumulative, uniform)
        return self

    def predict(self, snapshot, home_form=0., away_form=0., paths=512, seed=37,
                form_half_life=150, pace=None):
        rng = np.random.default_rng(seed)
        clock = np.full(paths, snapshot.remaining, dtype=float)
        margin = np.full(paths, snapshot.margin, dtype=int)
        home = np.full(paths, snapshot.offense_home == 1, dtype=bool)
        if snapshot.offense_home < 0:
            home = rng.random(paths) < 0.5
        elapsed = np.zeros(paths)
        for _ in range(400):
            overtime = (clock <= 0) & (margin == 0)
            clock[overtime] = 300
            # Use a neutral jump-ball draw to start each overtime.
            jump = rng.random(paths) < 0.5
            home[overtime] = jump[overtime]
            active = clock > 0
            if not active.any():
                # Add half a win and half a loss to stabilize finite-path log loss.
                return (np.count_nonzero(margin > 0) + 0.5) / (paths + 1)
            side = np.where(home, 1, -1)
            cell = time_bin(clock) * 5 + margin_bin(side * margin)
            form = np.where(home, home_form, away_form) * np.exp2(-elapsed / form_half_life)
            # 0.25 converts a shot log-odds shift near 50% to a make-rate shift.
            # 2.3 points per field goal and the empirical point variance give
            # a conservative conversion from shooting form to possession tilt.
            tilt = 0.65 * self.elo_slope * snapshot.elo_edge * side / 400 + 0.32 * form
            tilt_index = np.clip(np.rint(tilt / 0.05).astype(int) + 20, 0, 40)
            outcome = self.lookup[cell, tilt_index, rng.integers(2048, size=paths)]
            duration = SECONDS[outcome]
            if pace is not None:
                duration = np.where(clock > 60, np.maximum(1., duration / pace), duration)
            scores = active & (duration <= clock)
            margin[scores] += side[scores] * POINTS[outcome[scores]]
            elapsed[active] += np.minimum(duration[active], clock[active])
            clock[active] -= duration[active]
            home[active] = ~home[active]
        raise RuntimeError("Possession path failed to reach a final outcome.")


class RegulationSimulator:
    def __init__(self, quarter_models):
        self.lookup = np.stack([model.lookup for model in quarter_models])
        self.elo_slopes = np.array([model.elo_slope for model in quarter_models])

    def predict_batch(self, states, forms, paths, seed):
        """Start from the current state and enforce the clock and inbound rules."""
        if len(states) == 0:
            return np.empty(0)
        rng = np.random.default_rng(seed)
        shape = (len(states), paths)
        clocks = np.broadcast_to(states.clock.to_numpy().reshape(-1, 1), shape).copy()
        periods = np.broadcast_to(states.period.to_numpy().reshape(-1, 1), shape).copy()
        margins = np.broadcast_to(states.margin.to_numpy().reshape(-1, 1), shape).copy()
        current = states.offense_home.to_numpy().reshape(-1, 1)
        starter = states.opening_home.to_numpy().reshape(-1, 1)
        opening_home = np.where(starter < 0, rng.random(shape) < 0.5, starter == 1)
        home = np.where(current < 0, rng.random(shape) < 0.5, current == 1)
        strength = states.elo_edge.to_numpy().reshape(-1, 1) / 400
        elapsed = np.zeros(shape)
        active = np.ones(shape, dtype=bool)
        for _ in range(1500):
            if not active.any():
                return ((margins > 0).sum(axis=1) + 0.5) / (paths + 1)
            side = np.where(home, 1, -1)
            # Overtime reuses the fourth-quarter kernel.
            phases = np.minimum(periods, 4) - 1
            cell = time_bin(clocks) * 5 + margin_bin(side * margins)
            form = np.where(home, forms[:, :1], forms[:, 1:]) * np.exp2(-elapsed / 360)
            tilt = 0.65 * self.elo_slopes[phases] * strength * side + 0.32 * form
            tilt_index = np.clip(np.rint(tilt / 0.05).astype(int) + 20, 0, 40)
            outcome = self.lookup[phases, cell, tilt_index, rng.integers(2048, size=shape)]
            duration = SECONDS[outcome]
            scores = active & (duration <= clocks)
            margins[scores] += side[scores] * POINTS[outcome[scores]]
            elapsed[active] += np.minimum(clocks[active], duration[active])
            clocks[active] = np.maximum(0, clocks[active] - duration[active])
            home[active] = ~home[active]

            boundary = active & (clocks <= 0)
            quarter_end = boundary & (periods < 4)
            overtime = boundary & (periods >= 4) & (margins == 0)
            active &= ~boundary | quarter_end | overtime
            periods[quarter_end | overtime] += 1
            clocks[quarter_end] = 720
            clocks[overtime] = 300
            # Q2 and Q3 open with the team opposite the first possession.
            # Q4 opens with the team that won the opening possession.
            home[quarter_end] = np.where(periods[quarter_end] == 4, opening_home[quarter_end],
                                         ~opening_home[quarter_end])
            if overtime.any():
                home[overtime] = rng.random(overtime.sum()) < 0.5
        raise RuntimeError("A simulated game did not reach a terminal outcome.")

    def predict(self, states, forms, paths, batch=32):
        results = []
        for start in range(0, len(states), batch):
            subset = states.iloc[start:start + batch]
            first = subset.iloc[0]
            seed = int(first.game_id) ^ int(first.id) if str(first.id).isdigit() else int(first.game_id)
            results.append(self.predict_batch(subset, forms[start:start + batch], paths, seed))
        return np.concatenate(results) if results else np.empty(0)
