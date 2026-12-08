"""Historical shot model and a forward-only Bayesian form filter."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORIES = ["shooter", "shooter_worth", "type_text"]
NUMBERS = ["distance", "worth", "missing_distance"]
GRID = np.linspace(-4, 4, 41)
NORMAL = np.exp(-GRID**2 / 2)
NORMAL /= NORMAL.sum()


def fit_static(shots):
    encoder = ColumnTransformer([
        ("player_and_shot_type", OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
        ("context", StandardScaler(), NUMBERS),
    ], sparse_threshold=1)
    classifier = LogisticRegression(C=0.35, solver="liblinear")
    classifier.fit(encoder.fit_transform(shots), shots.made)
    return encoder, classifier


def static_probability(model, shots):
    encoder, classifier = model
    return classifier.predict_proba(encoder.transform(shots))[:, 1]


def filter_form(shots, baseline, scale, half_life):
    """Discretized, mean-reverting latent log-odds, reset each game and player."""
    if scale == 0:
        return baseline.copy(), np.zeros(len(shots))
    half_life = float(half_life)
    p = np.clip(baseline, 1e-6, 1 - 1e-6)
    log_odds = np.log(p / (1 - p))
    group = shots.groupby(["game_id", "shooter"], sort=False)
    sequence = group.cumcount().to_numpy()
    group_id = group.ngroup().to_numpy()
    elapsed = shots.elapsed.to_numpy()
    made = shots.made.to_numpy().astype(bool)
    dt = np.maximum(0, shots.elapsed.sub(group.elapsed.shift()).fillna(0).to_numpy())
    # Elapsed time is bucketed in 15-second increments to reuse transition matrices.
    gaps = np.minimum(80, np.rint(dt / 15).astype(int))
    matrices = {0: np.eye(len(GRID))}
    for gap in np.unique(gaps[gaps > 0]):
        rho = 2 ** (-15 * gap / half_life)
        transition = np.exp(-0.5 * (GRID[None, :] - rho * GRID[:, None]) ** 2 / (1 - rho**2))
        matrices[gap] = transition / transition.sum(axis=1, keepdims=True)
    prior = np.broadcast_to(NORMAL, (group.ngroups, len(GRID))).copy()
    forecast = np.empty(len(shots))
    posterior_form = np.empty(len(shots))
    # Center each shot's initial marginal forecast on the historical model.
    # This keeps the comparison focused on information from prior attempts.
    reset_context = log_odds.copy()
    for _ in range(3):
        stationary = 1 / (1 + np.exp(-(reset_context[:, None] + scale * GRID)))
        error = np.sum(stationary * NORMAL, axis=1) - p
        slope = np.sum(stationary * (1 - stationary) * NORMAL, axis=1)
        reset_context -= error / np.maximum(slope, 1e-8)
    for attempt in range(sequence.max() + 1):
        indices = np.flatnonzero(sequence == attempt)
        ids = group_id[indices]
        weights = prior[ids].copy()
        for gap in np.unique(gaps[indices][gaps[indices] > 0]):
            match = gaps[indices] == gap
            weights[match] = np.einsum("ij,jk->ik", weights[match], matrices[gap])
        likelihood = 1 / (1 + np.exp(-(reset_context[indices, None] + scale * GRID)))
        forecast[indices] = (weights * likelihood).sum(axis=1)
        weights *= np.where(made[indices, None], likelihood, 1 - likelihood)
        weights /= weights.sum(axis=1, keepdims=True)
        prior[ids] = weights
        posterior_form[indices] = scale * np.sum(weights * GRID, axis=1)
    return forecast, posterior_form
