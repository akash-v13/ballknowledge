"""
ml/play_probability.py — Probability estimator for named plays.

Given a Play (with per-role primary actions in the Synergy taxonomy) and a
5-player offense (and optionally a defense), estimate the play's expected
points-per-possession by combining multiple data sources per role:

  Tier A (synergy):     synergy_play_types.ppp for the assigned action.
  Tier B (shot_zone):   shot_charts-derived PPP from the actual shot zones
                        a given action lives in (e.g. Spotup → above-the-break
                        3, corner 3, mid-range). Preferred when the sample
                        size is healthy; shrinks back toward Tier A otherwise.
  Tier 2 (defense adj): player_matchups multiplier on top of the Tier-A/B
                        baseline when defense_ids are passed.

Each row carries the source so the API + UI can show *which* data fed the
rating, and a sample size flag for transparency.
"""

import json
import logging
import pathlib
import sqlite3
import sys
from dataclasses import dataclass
from typing import Optional

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from db.database import get_connection

logger = logging.getLogger(__name__)


# Shooter / support weights for the play-level PPP aggregation.
SHOOTER_WEIGHT  = 1.0
SUPPORT_WEIGHT  = 0.4

# Fallback when a player has no Synergy or shot-zone data for the action.
LEAGUE_DEFAULT_PPP = 1.00

# Shot-zone Tier B settings: minimum shots needed before we trust the zone-
# based PPP fully; below this we shrink toward the synergy baseline.
SHOT_ZONE_TRUST_FLOOR = 30
SHOT_ZONE_FULL_TRUST  = 100   # at this sample size we use shot-zone unshrunk


# Action → set of shot_zone_basic values to aggregate when computing Tier B
# expected PPP. Actions whose shot location varies wildly (PRBallHandler,
# Isolation, Transition, Handoff) deliberately don't have a zone mapping —
# the shot-zone signal is too noisy to override Synergy for them.
ACTION_TO_SHOT_ZONES: dict[str, tuple[str, ...]] = {
    "Spotup":     ("Above the Break 3", "Left Corner 3", "Right Corner 3", "Mid-Range"),
    "OffScreen":  ("Mid-Range", "Above the Break 3"),
    "Cut":        ("Restricted Area", "In The Paint (Non-RA)"),
    "OffRebound": ("Restricted Area", "In The Paint (Non-RA)"),
    "Postup":     ("Restricted Area", "In The Paint (Non-RA)", "Mid-Range"),
}


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class RoleBreakdownRow:
    role:                 int
    player_id:            int
    player_name:          str
    primary_action:       str
    ppp:                  float
    is_shooter:           bool
    weight:               float
    ppp_source:           str           = "synergy"   # synergy / shot_zone / blended / default
    sample_size:          Optional[int] = None        # shots considered for shot_zone / blended
    defender_id:          Optional[int] = None
    defender_name:        Optional[str] = None
    defender_adjustment:  Optional[float] = None   # multiplicative factor applied (or None)


@dataclass
class PlayProbabilityResult:
    play_id:           str
    play_name:         str
    season:            str
    predicted_ppp:     float          # weighted aggregation across roles
    shooters_avg_ppp:  float          # average across shooter roles only
    lineup_avg_ppp:    float          # average across all 5 roles
    role_breakdown:    list[RoleBreakdownRow]
    notes:             list[str]      # warnings / data-quality flags


# ---------------------------------------------------------------------------
# Estimator
# ---------------------------------------------------------------------------

class PlayProbabilityEstimator:
    """
    Stateless wrapper over the DB. Build it once per request — caching is
    cheap because the queries hit indexed columns.
    """

    def __init__(
        self,
        season: str,
        db_path: Optional[pathlib.Path] = None,
    ):
        self.season = season
        self.db_path = db_path

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def estimate(
        self,
        play: dict,
        offense_ids: list[int],
        defense_ids: Optional[list[int]] = None,
    ) -> PlayProbabilityResult:
        """
        Args:
            play:        the play dict as returned by `load_play_from_db()` —
                         contains id, name, role_actions, shooters
            offense_ids: 5 player IDs in role order (offense_ids[0] = role 1)
            defense_ids: optional 5 defender IDs, same role order

        Returns:
            PlayProbabilityResult with role-by-role breakdown.
        """
        if len(offense_ids) != 5:
            raise ValueError(f"offense_ids must have 5 entries, got {len(offense_ids)}")
        if defense_ids is not None and len(defense_ids) != 5:
            raise ValueError(f"defense_ids must have 5 entries, got {len(defense_ids)}")

        role_actions = play["role_actions"]
        shooters = set(play["shooters"])
        notes: list[str] = []

        conn = get_connection(self.db_path) if self.db_path else get_connection()
        try:
            rows: list[RoleBreakdownRow] = []
            for role in (1, 2, 3, 4, 5):
                player_id = offense_ids[role - 1]
                action = role_actions[str(role)]["primary_action"]

                ppp, ppp_source, sample_size = self._resolve_action_ppp(
                    conn, player_id, action,
                )
                if ppp_source == "default":
                    notes.append(
                        f"role {role}: no PPP data for player {player_id} "
                        f"in '{action}' for {self.season} — using league default {LEAGUE_DEFAULT_PPP}"
                    )

                # Tier 2 defensive adjustment.
                defender_id = None
                defender_name = None
                adjustment = None
                if defense_ids is not None:
                    defender_id = defense_ids[role - 1]
                    adjustment = self._lookup_defender_adjustment(
                        conn, defender_id=defender_id, offender_id=player_id,
                    )
                    if adjustment is not None:
                        ppp *= adjustment
                    defender_name = self._lookup_player_name(conn, defender_id)

                player_name = self._lookup_player_name(conn, player_id)
                is_shooter = role in shooters
                weight = SHOOTER_WEIGHT if is_shooter else SUPPORT_WEIGHT
                rows.append(RoleBreakdownRow(
                    role=role, player_id=player_id, player_name=player_name,
                    primary_action=action, ppp=round(ppp, 3),
                    is_shooter=is_shooter, weight=weight,
                    ppp_source=ppp_source,
                    sample_size=sample_size,
                    defender_id=defender_id,
                    defender_name=defender_name,
                    defender_adjustment=(round(adjustment, 3) if adjustment is not None else None),
                ))

        finally:
            conn.close()

        # Aggregations
        total_w = sum(r.weight for r in rows)
        weighted_ppp = sum(r.ppp * r.weight for r in rows) / total_w if total_w else 0.0
        shooter_rows = [r for r in rows if r.is_shooter]
        shooters_avg = (
            sum(r.ppp for r in shooter_rows) / len(shooter_rows)
            if shooter_rows else 0.0
        )
        lineup_avg = sum(r.ppp for r in rows) / len(rows) if rows else 0.0

        return PlayProbabilityResult(
            play_id=play["play_id"],
            play_name=play["name"],
            season=self.season,
            predicted_ppp=round(weighted_ppp, 3),
            shooters_avg_ppp=round(shooters_avg, 3),
            lineup_avg_ppp=round(lineup_avg, 3),
            role_breakdown=rows,
            notes=notes,
        )

    # -----------------------------------------------------------------------
    # Lookups
    # -----------------------------------------------------------------------

    def _resolve_action_ppp(
        self, conn: sqlite3.Connection, player_id: int, action: str,
    ) -> tuple[float, str, Optional[int]]:
        """
        Tier-resolution waterfall for a single (player, action).
        Returns (ppp, source, sample_size) where source ∈
        {'shot_zone', 'blended', 'synergy', 'default'} so the breakdown can
        show users *which* data fed the rating.

        - If the action has a shot-zone mapping AND the player has ≥
          SHOT_ZONE_TRUST_FLOOR shots in those zones, use shot_charts-derived
          PPP, optionally shrunk toward Synergy when the sample is between
          floor and full-trust thresholds.
        - Otherwise return Synergy PPP straight, or league default if missing.
        """
        synergy_ppp, synergy_found = self._lookup_synergy_ppp(conn, player_id, action)

        if action in ACTION_TO_SHOT_ZONES:
            zone_ppp, n = self._lookup_shot_zone_ppp(conn, player_id, action)
            if zone_ppp is not None and n >= SHOT_ZONE_TRUST_FLOOR:
                if n >= SHOT_ZONE_FULL_TRUST or not synergy_found:
                    return zone_ppp, "shot_zone", n
                # Shrink toward synergy: weight = (n - floor) / (full - floor)
                w = (n - SHOT_ZONE_TRUST_FLOOR) / (SHOT_ZONE_FULL_TRUST - SHOT_ZONE_TRUST_FLOOR)
                blended = w * zone_ppp + (1 - w) * synergy_ppp
                return blended, "blended", n

        if synergy_found:
            return synergy_ppp, "synergy", None
        return LEAGUE_DEFAULT_PPP, "default", None

    def _lookup_synergy_ppp(
        self, conn: sqlite3.Connection, player_id: int, action: str,
    ) -> tuple[float, bool]:
        """Return (ppp, found). Falls back to league default when missing."""
        row = conn.execute(
            """
            SELECT ppp FROM synergy_play_types
            WHERE player_id = ? AND season = ?
              AND play_type = ? AND type_grouping = 'offensive'
            """,
            (player_id, self.season, action),
        ).fetchone()
        if row and row["ppp"] is not None:
            return float(row["ppp"]), True
        return LEAGUE_DEFAULT_PPP, False

    def _lookup_shot_zone_ppp(
        self, conn: sqlite3.Connection, player_id: int, action: str,
    ) -> tuple[Optional[float], int]:
        """
        Return (expected_ppp, n_shots) computed from this player's shots in
        the zones associated with `action`. Expected PPP = total points /
        total shots (counting 2pt makes as 2, 3pt makes as 3, misses as 0).
        Returns (None, 0) when shot_charts has no data for the season — that's
        the bulk archive coverage gap (only 2023-24, 2024-25, 2025-26 currently).
        """
        zones = ACTION_TO_SHOT_ZONES.get(action)
        if not zones:
            return None, 0

        placeholders = ",".join("?" * len(zones))
        row = conn.execute(
            f"""
            SELECT
                SUM(CASE WHEN sc.made_flag = 1 AND sc.shot_type LIKE '3%%' THEN 3
                         WHEN sc.made_flag = 1                              THEN 2
                         ELSE 0 END)  AS pts,
                COUNT(*)              AS shots
            FROM shot_charts sc
            JOIN games g ON g.game_id = sc.game_id
            WHERE sc.player_id = ?
              AND g.season = ?
              AND sc.shot_zone_basic IN ({placeholders})
            """,
            (player_id, self.season, *zones),
        ).fetchone()
        if not row or not row["shots"]:
            return None, 0
        n = int(row["shots"])
        return float(row["pts"]) / n, n

    def _lookup_defender_adjustment(
        self, conn: sqlite3.Connection, defender_id: int, offender_id: int,
    ) -> Optional[float]:
        """
        Return a multiplicative PPP adjustment in [0.7, 1.3] based on the
        defender's overall FG% allowed across all their matchups in
        `self.season`'s games. Returns None when the data is too sparse.

        Heuristic: a defender who has held offenders to fg% 5pp below
        league average gets ~0.85x; equally a 5pp-above defender gets ~1.15x.
        """
        row = conn.execute(
            """
            SELECT
                SUM(matchup_fgm)        AS fgm,
                SUM(matchup_fga)        AS fga,
                SUM(partial_possessions) AS poss
            FROM player_matchups pm
            JOIN games g ON g.game_id = pm.game_id
            WHERE pm.defender_id = ? AND g.season = ?
            """,
            (defender_id, self.season),
        ).fetchone()
        if not row or not row["fga"] or row["fga"] < 50:
            return None

        defender_fg_pct = float(row["fgm"]) / float(row["fga"])
        # 0.45 is roughly league-average shooter FG% — anything lower than
        # this is good defense, higher is bad defense.
        league_baseline = 0.45
        delta = defender_fg_pct - league_baseline

        # Each percentage-point of defensive impact moves the multiplier by
        # ~3% from neutral. Clamp aggressively so a single noisy data point
        # can't push a prediction into nonsense territory.
        adjustment = 1.0 + (delta * 3.0)
        return max(0.7, min(1.3, adjustment))

    def _lookup_player_name(
        self, conn: sqlite3.Connection, player_id: int,
    ) -> str:
        row = conn.execute(
            "SELECT first_name || ' ' || last_name AS full_name FROM players "
            "WHERE player_id = ?",
            (player_id,),
        ).fetchone()
        return row["full_name"] if row else f"Player {player_id}"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_play_from_db(conn: sqlite3.Connection, play_id: str) -> Optional[dict]:
    """Return the play dict (with parsed JSON columns) or None."""
    row = conn.execute(
        """
        SELECT play_id, name, family, team, season, source_page,
               description, role_actions, shooters, frames
        FROM plays WHERE play_id = ?
        """,
        (play_id,),
    ).fetchone()
    if row is None:
        return None
    out = dict(row)
    out["role_actions"] = json.loads(out["role_actions"])
    out["shooters"]     = json.loads(out["shooters"])
    out["frames"]       = json.loads(out["frames"])
    return out


def list_plays(
    conn: sqlite3.Connection,
    team: Optional[str] = None,
    family: Optional[str] = None,
    season: Optional[str] = None,
) -> list[dict]:
    """Return a list of play summaries matching the filters."""
    where: list[str] = []
    params: list = []
    if team:
        where.append("team = ?"); params.append(team)
    if family:
        where.append("family = ?"); params.append(family)
    if season:
        where.append("season = ?"); params.append(season)
    sql = (
        "SELECT play_id, name, family, team, season, source_page, description "
        "FROM plays"
    )
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY team, family, name"
    return [dict(r) for r in conn.execute(sql, params).fetchall()]
