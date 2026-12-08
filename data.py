"""Convert SportsDataverse's ESPN play-by-play into causal game states."""
from pathlib import Path

import numpy as np
import pandas as pd
from pyarrow.parquet import ParquetFile

COLUMNS = [
    "id", "game_id", "game_play_number", "game_date", "season_type", "period",
    "clock_display_value", "home_score", "away_score", "type_text", "text",
    "home_team_id", "away_team_id", "team_id", "athlete_id_1", "athlete_id_2",
    "shooting_play", "scoring_play", "points_attempted", "score_value",
]


def load_plays(directory: Path, season: int, season_types=(2,)) -> pd.DataFrame:
    archive = ParquetFile(directory / f"play_by_play_{season}.parquet")
    columns = COLUMNS.copy()
    has_attempt_value = "points_attempted" in archive.schema_arrow.names
    if not has_attempt_value:
        columns.remove("points_attempted")
    plays = archive.read(columns=columns).to_pandas()
    if not has_attempt_value:
        plays["points_attempted"] = np.nan
    plays = plays.loc[plays.season_type.isin(season_types)].sort_values(["game_id", "game_play_number"])
    clock = plays.clock_display_value.str.extract(r"^(\d+):(\d+(?:\.\d+)?)$")
    plays["clock"] = clock[0].astype(float) * 60 + clock[1].astype(float)
    final = plays.groupby("game_id").tail(1)
    complete = final.clock.eq(0) & final.period.ge(4) & final.home_score.ne(final.away_score)
    winners = final.loc[complete].set_index("game_id").eval("home_score > away_score")
    plays = plays[plays.game_id.isin(winners.index)].copy()
    plays["home_win"] = plays.game_id.map(winners).astype(int)
    remaining = np.where(plays.period.le(4), (4 - plays.period) * 720, 0)
    plays["remaining"] = remaining + plays.clock
    plays["margin"] = plays.home_score - plays.away_score
    plays["season"] = season
    return plays


def extract_shots(plays: pd.DataFrame) -> pd.DataFrame:
    shot = plays.loc[plays.shooting_play & ~plays.type_text.str.contains("Free Throw", case=False, na=False)].copy()
    text = shot.text.fillna("")
    shot["worth"] = np.where(
        shot.points_attempted.isin([2, 3]), shot.points_attempted,
        np.where(text.str.contains(r"\b(?:three[ -]point|3[ -]point)\b", case=False, regex=True), 3, 2),
    ).astype(int)
    shot["distance"] = text.str.extract(r"(\d+)-foot", expand=False).astype(float).clip(0, 45)
    close = shot.type_text.str.contains("layup|dunk|tip", case=False, na=False)
    shot.loc[close & shot.distance.isna(), "distance"] = 2
    shot["missing_distance"] = shot.distance.isna()
    shot["distance"] = shot.distance.fillna(shot.worth.map({2: 12, 3: 25}))
    # ESPN usually names the defender first on explicitly blocked attempts.
    blocked = text.str.contains(r"\bblocks\b", case=False, regex=True)
    shot["shooter"] = shot.athlete_id_1.where(~blocked, shot.athlete_id_2)
    shot["made"] = shot.score_value.eq(shot.worth).astype(int)
    shot["elapsed"] = np.where(shot.period.le(4), 720 * shot.period, 2880 + 300 * (shot.period - 4)) - shot.clock
    shot = shot.dropna(subset=["shooter", "elapsed", "type_text"])
    shot["shooter"] = shot.shooter.astype(int).astype(str)
    shot["shooter_worth"] = shot.shooter + "_" + shot.worth.astype(str)
    return shot.reset_index(drop=True)


def shot_zones(shots):
    return np.select([shots.worth.eq(3), shots.distance.le(5), shots.distance.le(14)],
                     ["three", "rim", "short"], default="long")


def infer_offense(plays: pd.DataFrame) -> pd.Series:
    """Infer team possession at event boundaries using only observed events."""
    kinds = plays.type_text.fillna("").str.lower()
    valid_team = plays.team_id.eq(plays.home_team_id) | plays.team_id.eq(plays.away_team_id)
    other = plays.away_team_id.where(plays.team_id.eq(plays.home_team_id), plays.home_team_id)
    rebound = kinds.str.contains("rebound", regex=False)
    turnover = kinds.str.contains("turnover", regex=False)
    field_goal = plays.shooting_play & ~kinds.str.contains("free throw", regex=False)
    final_free_throw = kinds.str.extract(r"free throw\s*-\s*(\d) of (\d)").fillna("")
    ordinary_final_ft = final_free_throw[0].eq(final_free_throw[1]) & final_free_throw[0].ne("")
    known = plays.team_id.where(valid_team & (rebound | plays.shooting_play))
    transfers = (plays.scoring_play & (field_goal | ordinary_final_ft)) | turnover
    known = known.mask(valid_team & transfers, other)
    return known.groupby([plays.game_id, plays.period]).ffill()
