"""
ml/features.py — Feature assembly for lineup efficiency and play recommendation.

Responsibilities:
  - Build per-player feature vectors from synergy + season stats + pass tracking
  - Aggregate 5-player vectors into lineup-level features
  - Assemble labeled training rows (lineup pair → NET_RATING)
  - Expose a clean FeatureStore class consumed by both models

Feature taxonomy
----------------
Per-player (22 features × 10 players = 220 raw, reduced by aggregation):
  Synergy PPP per play type  (10 play types × offensive)
  Season stats               (pts_pg, reb_pg, ast_pg, fg_pct, fg3_pct,
                              ts_pct, usg_pct, def_rating)
  Position encoding          (G/F/C → 0/1/2)

Per-lineup (aggregated from 5 players):
  mean / std / max / min of each player feature
  → 22 features × 4 aggregations = 88 lineup features

Full model input:
  offense_features (88) + defense_features (88) = 176 features → NET_RATING
"""

import json
import logging
import pathlib
import sys
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from db.database import get_connection
from ingestion.utils import make_lineup_key

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SYNERGY_PLAY_TYPES = [
    "PRBallHandler",
    "PRRollMan",
    "Isolation",
    "Transition",
    "Postup",
    "Spotup",
    "Handoff",
    "Cut",
    "OffScreen",
    "OffRebound",
]

POSITION_MAP = {"G": 0.0, "F": 1.0, "C": 2.0}

PLAYER_FEATURE_COLS = (
    [f"syn_{pt}" for pt in SYNERGY_PLAY_TYPES]   # 10 synergy features
    + [
        "pts_pg", "reb_pg", "ast_pg",
        "fg_pct", "fg3_pct", "ts_pct",
        "usg_pct", "def_rating",
        "position_enc",
    ]                                              # 9 season/physical features
)   # total: 19 player features

AGGS = ["mean", "std", "max", "min"]


# ---------------------------------------------------------------------------
# FeatureStore
# ---------------------------------------------------------------------------

class FeatureStore:
    """
    Builds and caches ML feature matrices from the SQLite database.

    Usage (single season — back-compat):
        fs = FeatureStore(season="2023-24")
        X, y, meta = fs.build_training_data()

    Usage (pooled multi-season):
        fs = FeatureStore(seasons=["2015-16", ..., "2024-25"])
        X, y, meta = fs.build_training_data()    # rows tagged with season

    Inference (per-call season override):
        vec = fs.lineup_features([2544, ...], season="2024-25")

    Player features are season-specific (synergy + season stats vary by year),
    so each season has its own cached player matrix.
    """

    def __init__(
        self,
        season: Optional[str] = None,
        seasons: Optional[list[str]] = None,
        db_path: Optional[pathlib.Path] = None,
        min_lineup_minutes: float = 20.0,
    ):
        if season is not None and seasons is not None:
            raise ValueError("provide either `season` or `seasons`, not both")
        if seasons is None:
            seasons = [season] if season is not None else ["2023-24"]
        if not seasons:
            raise ValueError("seasons must be non-empty")

        self.seasons: list[str] = list(seasons)
        # Default season for single-arg lookups is the most recent — that's
        # the inference target for predict_lineup() etc.
        self.season: str = self.seasons[-1]
        self.db_path = db_path
        self.min_lineup_minutes = min_lineup_minutes

        # Lazy-loaded caches keyed by season
        self._player_dfs: dict[str, pd.DataFrame] = {}
        self._lineup_dfs: dict[str, pd.DataFrame] = {}

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def player_features(self, player_id: int, season: Optional[str] = None) -> np.ndarray:
        """Return a 1-D feature vector for a single player (19 features)."""
        season = season or self.season
        df = self._get_player_df(season)
        if player_id not in df.index:
            logger.warning(
                "player_id=%d not in feature store for %s — using zeros",
                player_id, season,
            )
            return np.zeros(len(PLAYER_FEATURE_COLS))
        return df.loc[player_id, PLAYER_FEATURE_COLS].values.astype(float)

    def lineup_features(
        self, player_ids: list[int], season: Optional[str] = None,
    ) -> np.ndarray:
        """
        Aggregate 5 player feature vectors into a single lineup vector.
        Returns array of shape (n_lineup_features,). Uses the given season's
        player data (defaulting to the most recent season the store knows).
        """
        if len(player_ids) != 5:
            raise ValueError(f"lineup must have exactly 5 players, got {len(player_ids)}")

        season = season or self.season
        vectors = np.stack([self.player_features(pid, season) for pid in player_ids])

        parts = []
        for agg in AGGS:
            if agg == "mean":
                parts.append(vectors.mean(axis=0))
            elif agg == "std":
                parts.append(vectors.std(axis=0))
            elif agg == "max":
                parts.append(vectors.max(axis=0))
            elif agg == "min":
                parts.append(vectors.min(axis=0))

        return np.concatenate(parts)   # shape: (19 * 4,) = 76

    @property
    def feature_dim(self) -> int:
        """Total feature dimension for a single lineup vector."""
        return len(PLAYER_FEATURE_COLS) * len(AGGS)

    @property
    def model_input_dim(self) -> int:
        """Total feature dimension for offense+defense pair."""
        return self.feature_dim * 2

    def lineup_feature_names(self) -> list[str]:
        """Return feature names matching lineup_features() output order."""
        names = []
        for agg in AGGS:
            for col in PLAYER_FEATURE_COLS:
                names.append(f"{agg}_{col}")
        return names

    def model_feature_names(self) -> list[str]:
        """Feature names for the full offense+defense model input."""
        off = [f"off_{n}" for n in self.lineup_feature_names()]
        def_ = [f"def_{n}" for n in self.lineup_feature_names()]
        return off + def_

    def build_training_data(
        self,
    ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Join lineup_stats with player features to produce a labeled dataset.
        For multi-season FeatureStores, all seasons are pooled into one matrix
        with a `season` column in `meta` so callers can stratify if desired.

        Returns:
            X:    np.ndarray shape (n_samples, feature_dim)
            y:    np.ndarray shape (n_samples,)              — net_rating labels
            meta: pd.DataFrame with lineup_key, season, gp, min columns
        """
        X_rows, y_vals, meta_rows = [], [], []
        per_season_counts: dict[str, int] = {}

        for season in self.seasons:
            try:
                lineup_df = self._get_lineup_df(season)
            except RuntimeError as exc:
                logger.warning("Skipping season %s: %s", season, exc)
                continue

            seen = 0
            for _, row in lineup_df.iterrows():
                try:
                    player_ids = json.loads(row["player_ids"])
                except (json.JSONDecodeError, TypeError):
                    continue
                if len(player_ids) != 5:
                    continue
                try:
                    vec = self.lineup_features(player_ids, season=season)
                except Exception as exc:
                    logger.debug("Skipping lineup %s: %s", row["lineup_key"], exc)
                    continue

                X_rows.append(vec)
                y_vals.append(float(row["net_rating"]))
                meta_rows.append({
                    "lineup_key": row["lineup_key"],
                    "season":     row["season"],
                    "gp":         row["gp"],
                    "min":        row["min"],
                })
                seen += 1
            per_season_counts[season] = seen

        if not X_rows:
            raise RuntimeError(
                f"No training data assembled for seasons {self.seasons}. "
                "Run ingest_analytics for those seasons first."
            )

        X    = np.stack(X_rows)
        y    = np.array(y_vals)
        meta = pd.DataFrame(meta_rows)

        logger.info(
            "Pooled training data: %d lineups across %d seasons (%s), "
            "%d features, NET_RATING range [%.1f, %.1f]",
            len(X_rows), len(per_season_counts),
            ", ".join(f"{s}:{n}" for s, n in per_season_counts.items()),
            X.shape[1], y.min(), y.max(),
        )
        return X, y, meta

    def build_matchup_data(self) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Build offense-vs-defense training data from possession_events.
        Requires possession_events table populated with both lineup keys.

        Returns:
            X:    shape (n_samples, model_input_dim)  — offense + defense features
            y:    shape (n_samples,)                  — points (0/2/3)
            meta: DataFrame with possession metadata
        """
        conn = get_connection(self.db_path) if self.db_path else get_connection()
        try:
            df = pd.read_sql_query(
                """
                SELECT possession_id, offense_lineup_key, defense_lineup_key,
                       play_type, outcome, points
                FROM possession_events
                WHERE offense_lineup_key IS NOT NULL
                  AND defense_lineup_key IS NOT NULL
                """,
                conn,
            )
        finally:
            conn.close()

        if df.empty:
            raise RuntimeError(
                "No possession_events with lineup keys found. "
                "Run game ingestion and lineup derivation first."
            )

        # Parse lineup keys back to player ID lists
        def _key_to_ids(key: str) -> list[int]:
            return [int(x) for x in key.split("-")]

        X_rows, y_vals, meta_rows = [], [], []
        for _, row in df.iterrows():
            try:
                off_ids = _key_to_ids(row["offense_lineup_key"])
                def_ids = _key_to_ids(row["defense_lineup_key"])
                if len(off_ids) != 5 or len(def_ids) != 5:
                    continue

                off_vec = self.lineup_features(off_ids)
                def_vec = self.lineup_features(def_ids)
                X_rows.append(np.concatenate([off_vec, def_vec]))
                y_vals.append(float(row["points"]))
                meta_rows.append({
                    "possession_id":       row["possession_id"],
                    "play_type":           row["play_type"],
                    "outcome":             row["outcome"],
                    "offense_lineup_key":  row["offense_lineup_key"],
                    "defense_lineup_key":  row["defense_lineup_key"],
                })
            except Exception as exc:
                logger.debug("Skipping possession %s: %s", row["possession_id"], exc)
                continue

        X    = np.stack(X_rows)
        y    = np.array(y_vals)
        meta = pd.DataFrame(meta_rows)
        logger.info("Matchup training data: %d possessions", len(X_rows))
        return X, y, meta

    # -----------------------------------------------------------------------
    # Internal loaders
    # -----------------------------------------------------------------------

    def _get_player_df(self, season: str) -> pd.DataFrame:
        """Load and cache the player feature matrix for one season."""
        if season in self._player_dfs:
            return self._player_dfs[season]

        conn = get_connection(self.db_path) if self.db_path else get_connection()
        try:
            stats_df = pd.read_sql_query(
                """
                SELECT player_id, pts_pg, reb_pg, ast_pg, fg_pct, fg3_pct,
                       ts_pct, usg_pct, def_rating
                FROM player_season_stats
                WHERE season = ?
                """,
                conn, params=(season,),
            )
            syn_df = pd.read_sql_query(
                """
                SELECT player_id, play_type, ppp
                FROM synergy_play_types
                WHERE season = ? AND type_grouping = 'offensive'
                """,
                conn, params=(season,),
            )
            pos_df = pd.read_sql_query("SELECT player_id, position FROM players", conn)
        finally:
            conn.close()

        if stats_df.empty:
            raise RuntimeError(
                f"No player_season_stats found for season {season}. "
                "Run ingest_analytics for this season first."
            )

        # Pivot synergy to wide format
        syn_wide = syn_df.pivot_table(
            index="player_id", columns="play_type", values="ppp", aggfunc="first",
        )
        syn_wide.columns = [f"syn_{c}" for c in syn_wide.columns]
        for pt in SYNERGY_PLAY_TYPES:
            col = f"syn_{pt}"
            if col not in syn_wide.columns:
                syn_wide[col] = np.nan
        syn_wide = syn_wide[[f"syn_{pt}" for pt in SYNERGY_PLAY_TYPES]]

        df = stats_df.set_index("player_id")
        df = df.join(syn_wide, how="left")
        df = df.join(pos_df.set_index("player_id")[["position"]], how="left")

        df["position_enc"] = df["position"].map(POSITION_MAP).fillna(1.0)
        df = df.drop(columns=["position"], errors="ignore")
        df = df.fillna(df.median(numeric_only=True))
        df = df[PLAYER_FEATURE_COLS]

        self._player_dfs[season] = df
        logger.info("Player feature matrix [%s]: %d players × %d features", season, *df.shape)
        return df

    def _get_lineup_df(self, season: str) -> pd.DataFrame:
        """Load reliable lineups (min filter applied) for one season."""
        if season in self._lineup_dfs:
            return self._lineup_dfs[season]

        conn = get_connection(self.db_path) if self.db_path else get_connection()
        try:
            df = pd.read_sql_query(
                """
                SELECT lineup_key, season, player_ids, gp, min, net_rating
                FROM lineup_stats
                WHERE season = ?
                  AND min >= ?
                  AND net_rating IS NOT NULL
                """,
                conn, params=(season, self.min_lineup_minutes),
            )
        finally:
            conn.close()

        self._lineup_dfs[season] = df
        logger.info("Loaded %d reliable lineups for season %s", len(df), season)
        return df
