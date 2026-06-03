"""
ingestion/ingest_analytics.py — Ingest L4 analytics data.

Endpoints:
    LeagueDashLineups   → lineup_stats
    SynergyPlayTypes    → synergy_play_types (all offensive play types)
    PlayerDashPtPass    → pass_tracking (per player, per season)

Run:
    python -m ingestion.ingest_analytics --season 2023-24
    python -m ingestion.ingest_analytics --season 2023-24 --player-id 2544
"""

import argparse
import json
import logging
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from db.database import (
    get_connection, init_db,
    upsert_lineup_stat, upsert_synergy_row, upsert_pass_row,
    upsert_player_season_stat, upsert_player,
)
from ingestion.utils import Checkpoint, make_lineup_key, rate_limited_call

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

CHECKPOINT_DIR = pathlib.Path(__file__).parent.parent / "checkpoints"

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


# ---------------------------------------------------------------------------
# Lineup stats
# ---------------------------------------------------------------------------

def ingest_lineup_stats(conn, season: str, min_minutes: float = 0) -> int:
    """
    Fetch league-wide 5-man lineup efficiency from LeagueDashLineups.
    Uses the Advanced measure type only — it carries GP, MIN, *and* every
    rating/percentage we need. Merging Base + Advanced was the previous
    approach but the endpoint paginates differently for each measure type,
    so the GROUP_ID intersection is tiny (~1% of rows).
    Returns count of rows upserted.
    """
    from nba_api.stats.endpoints import leaguedashlineups

    logger.info("Fetching lineup stats (Advanced) season=%s …", season)
    df = rate_limited_call(
        leaguedashlineups.LeagueDashLineups,
        season=season,
        measure_type_detailed_defense="Advanced",
        per_mode_detailed="Per100Possessions",
    ).get_data_frames()[0]

    count = 0
    for _, row in df.iterrows():
        # GROUP_ID accepts both old (" - "-joined) and new ("-id-...-id-")
        # formats; split on "-" and drop empty fragments.
        group_id = str(row["GROUP_ID"])
        raw_ids = [pid.strip() for pid in group_id.split("-") if pid.strip()]
        try:
            player_ids = [int(pid) for pid in raw_ids]
        except ValueError:
            logger.debug("Skipping malformed GROUP_ID: %s", group_id)
            continue
        if len(player_ids) != 5:
            continue

        lineup_key = make_lineup_key(player_ids)

        def _f(col, default=None):
            val = row.get(col, default)
            try:
                return float(val) if val is not None else default
            except (ValueError, TypeError):
                return default

        record = {
            "lineup_key": lineup_key,
            "season":     season,
            "player_ids": json.dumps(player_ids),
            "gp":         int(row.get("GP", 0) or 0),
            "min":        _f("MIN"),
            "off_rating": _f("OFF_RATING"),
            "def_rating": _f("DEF_RATING"),
            "net_rating": _f("NET_RATING"),
            "pace":       _f("PACE"),
            "ts_pct":     _f("TS_PCT"),
            "ast_pct":    _f("AST_PCT"),
            "reb_pct":    _f("REB_PCT"),
            "pie":        _f("PIE"),
        }
        upsert_lineup_stat(conn, record)
        count += 1

    logger.info("Upserted %d lineup stat rows for season %s", count, season)
    return count


# ---------------------------------------------------------------------------
# Synergy play types
# ---------------------------------------------------------------------------

def ingest_synergy(conn, season: str) -> int:
    """
    Fetch all offensive Synergy play types for all players.
    Iterates all play types defined in SYNERGY_PLAY_TYPES.
    Returns total rows upserted.
    """
    from nba_api.stats.endpoints import synergyplaytypes

    total = 0
    for play_type in SYNERGY_PLAY_TYPES:
        logger.info("Synergy play_type=%s season=%s …", play_type, season)
        try:
            endpoint = rate_limited_call(
                synergyplaytypes.SynergyPlayTypes,
                season=season,
                play_type_nullable=play_type,
                player_or_team_abbreviation="P",
                season_type_all_star="Regular Season",
                type_grouping_nullable="offensive",
                per_mode_simple="PerGame",
            )
        except Exception as exc:
            logger.error("Synergy fetch failed play_type=%s: %s", play_type, exc)
            continue

        df = endpoint.get_data_frames()[0]
        if df.empty:
            logger.warning("No synergy data for play_type=%s", play_type)
            continue

        for _, row in df.iterrows():
            def _f(col, default=None):
                val = row.get(col, default)
                try:
                    return float(val) if val is not None else default
                except (ValueError, TypeError):
                    return default

            player_id = int(row["PLAYER_ID"])

            # Historical Synergy data sometimes references G-League / two-way
            # players that aren't in CommonAllPlayers' response. Stub them to
            # satisfy the FK; ingest_reference can upgrade names later.
            exists = conn.execute(
                "SELECT 1 FROM players WHERE player_id = ?", (player_id,),
            ).fetchone()
            if not exists:
                player_name = str(row.get("PLAYER_NAME", "")).strip()
                first, _, last = (player_name or f"Player {player_id}").partition(" ")
                upsert_player(conn, {
                    "player_id": player_id,
                    "first_name": first or "Unknown",
                    "last_name":  last or str(player_id),
                    "is_active":  0, "height_in": None, "weight_lb": None,
                    "position":   None,
                })

            record = {
                "player_id":    player_id,
                "team_id":      int(row["TEAM_ID"]),
                "season":       season,
                "play_type":    play_type,
                "type_grouping": "offensive",
                "poss_pg":      _f("POSS"),
                "ppp":          _f("PPP"),
                "efg_pct":      _f("EFG_PCT"),
                "fg_pct":       _f("FG_PCT"),
                "tov_pct":      _f("TOV_PCT"),
                "percentile":   _f("PERCENTILE"),
            }
            upsert_synergy_row(conn, record)
            total += 1

        conn.commit()
        logger.info("  %d rows for %s", len(df), play_type)

    logger.info("Synergy ingestion complete — %d total rows", total)
    return total


# ---------------------------------------------------------------------------
# Pass tracking
# ---------------------------------------------------------------------------

def ingest_pass_tracking(
    conn,
    season: str,
    player_ids: list[int] | None = None,
) -> int:
    """
    Fetch pass tracking (PlayerDashPtPass) per player.
    If player_ids is None, reads all active player IDs from the DB.
    Returns total rows upserted.
    """
    from nba_api.stats.endpoints import playerdashptpass

    if player_ids is None:
        rows = conn.execute(
            "SELECT player_id FROM players WHERE is_active = 1"
        ).fetchall()
        player_ids = [r[0] for r in rows]

    logger.info("Fetching pass tracking for %d players season=%s …",
                len(player_ids), season)

    cp = Checkpoint(CHECKPOINT_DIR / f"passes_{season}.json")
    done: set[int] = set(int(x) for x in cp.get("done_player_ids", []))
    total = 0

    for player_id in player_ids:
        if player_id in done:
            continue

        try:
            endpoint = rate_limited_call(
                playerdashptpass.PlayerDashPtPass,
                player_id=player_id,
                per_mode_simple="PerGame",
                season=season,
                season_type_all_star="Regular Season",
            )
        except Exception as exc:
            logger.warning("Pass tracking failed player_id=%d: %s", player_id, exc)
            done.add(player_id)
            cp.set("done_player_ids", done)
            cp.save()
            continue

        dfs = endpoint.get_data_frames()
        passes_made = dfs[0] if len(dfs) > 0 else None

        if passes_made is not None and not passes_made.empty:
            for _, row in passes_made.iterrows():
                def _f(col, default=None):
                    val = row.get(col, default)
                    try:
                        return float(val) if val is not None else default
                    except (ValueError, TypeError):
                        return default

                receiver_id = row.get("PASS_TO_PLAYER_ID") or row.get("PLAYER2_ID")
                if not receiver_id:
                    continue

                record = {
                    "passer_id":   player_id,
                    "receiver_id": int(receiver_id),
                    "season":      season,
                    "frequency":   _f("FREQUENCY"),
                    "passes_pg":   _f("PASS"),
                    "ast_pg":      _f("AST"),
                    "fga_pg":      _f("FGA"),
                    "fg_pct":      _f("FG_PCT"),
                }
                upsert_pass_row(conn, record)
                total += 1

        conn.commit()
        done.add(player_id)
        cp.set("done_player_ids", done)
        cp.save()

    logger.info("Pass tracking complete — %d connection rows", total)
    return total


# ---------------------------------------------------------------------------
# Player season stats
# ---------------------------------------------------------------------------

def ingest_player_season_stats(conn, season: str) -> int:
    """
    Fetch per-player season averages via LeagueDashPlayerStats.
    Returns rows upserted.
    """
    from nba_api.stats.endpoints import leaguedashplayerstats

    logger.info("Fetching player season stats season=%s …", season)

    def _fetch(measure: str):
        return rate_limited_call(
            leaguedashplayerstats.LeagueDashPlayerStats,
            season=season,
            measure_type_detailed_defense=measure,
            per_mode_detailed="PerGame",
            season_type_all_star="Regular Season",
        ).get_data_frames()[0]

    base_df = _fetch("Base")
    adv_df  = _fetch("Advanced")
    merged  = base_df.merge(adv_df, on="PLAYER_ID", suffixes=("", "_adv"))

    count = 0
    for _, row in merged.iterrows():
        def _f(col, default=None):
            val = row.get(col, row.get(col + "_adv", default))
            try:
                return float(val) if val is not None else default
            except (ValueError, TypeError):
                return default

        player_id = int(row["PLAYER_ID"])
        exists = conn.execute(
            "SELECT 1 FROM players WHERE player_id = ?", (player_id,),
        ).fetchone()
        if not exists:
            name = str(row.get("PLAYER_NAME", "")).strip()
            first, _, last = (name or f"Player {player_id}").partition(" ")
            upsert_player(conn, {
                "player_id": player_id,
                "first_name": first or "Unknown",
                "last_name":  last or str(player_id),
                "is_active":  0, "height_in": None, "weight_lb": None,
                "position":   None,
            })

        record = {
            "player_id": player_id,
            "team_id":   int(row.get("TEAM_ID", 0) or 0),
            "season":    season,
            "gp":        int(row.get("GP", 0) or 0),
            "pts_pg":    _f("PTS"),
            "reb_pg":    _f("REB"),
            "ast_pg":    _f("AST"),
            "fg_pct":    _f("FG_PCT"),
            "fg3_pct":   _f("FG3_PCT"),
            "ts_pct":    _f("TS_PCT"),
            "usg_pct":   _f("USG_PCT"),
            "def_rating": _f("DEF_RATING"),
        }
        upsert_player_season_stat(conn, record)
        count += 1

    logger.info("Upserted %d player season stat rows", count)
    return count


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run(
    season: str,
    player_id: int | None = None,
    lineups: bool = True,
    synergy: bool = True,
    passes: bool = False,            # off by default — not consumed by current model
    player_stats: bool = True,
) -> None:
    init_db()
    conn = get_connection()
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        if lineups:
            ingest_lineup_stats(conn, season)
            conn.commit()

        if synergy:
            ingest_synergy(conn, season)
            conn.commit()

        if passes:
            ids = [player_id] if player_id else None
            ingest_pass_tracking(conn, season, player_ids=ids)
            conn.commit()

        if player_stats:
            ingest_player_season_stats(conn, season)
            conn.commit()

        logger.info("Analytics ingestion complete for season %s ✓", season)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest NBA analytics data")
    parser.add_argument("--season",    default="2023-24")
    parser.add_argument("--player-id", type=int, default=None,
                        help="Limit pass tracking to one player")
    parser.add_argument("--no-lineups",      action="store_true")
    parser.add_argument("--no-synergy",      action="store_true")
    parser.add_argument("--no-player-stats", action="store_true")
    parser.add_argument(
        "--passes", action="store_true",
        help="Include pass tracking (~6 min / 600 calls; not used by the current model)",
    )
    args = parser.parse_args()

    run(
        season=args.season,
        player_id=args.player_id,
        lineups=not args.no_lineups,
        synergy=not args.no_synergy,
        passes=args.passes,
        player_stats=not args.no_player_stats,
    )
