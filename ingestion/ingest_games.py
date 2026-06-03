"""
ingestion/ingest_games.py — Ingest games and play-by-play events (L2).

Most users should prefer `ingest_bulk.py` (covers PBP for entire seasons in
~14s instead of hours). This script is kept for two cases:

  1. Catch-up of recent games not yet in any bulk archive:
       python -m ingestion.ingest_games --since auto --season 2024-25
       python -m ingestion.ingest_games --since 2024-11-01 --season 2024-25

  2. Single-team backfill (legacy):
       python -m ingestion.ingest_games --team-id 1610612741 --season 2023-24

nba_api endpoints used:
    TeamGameLog   → game list per team (legacy mode)
    LeagueGameLog → all games league-wide (delta mode)
    PlayByPlayV3  → event-level PBP per game
"""

import argparse
import datetime
import json
import logging
import pathlib
import sqlite3
import sys
from typing import Optional

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from db.database import get_connection, init_db, upsert_game, insert_pbp_rows
from ingestion.utils import Checkpoint, parse_clock, rate_limited_call

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

CHECKPOINT_DIR = pathlib.Path(__file__).parent.parent / "checkpoints"


def _parse_team_ids_from_matchup(matchup: str, home_team_id: int) -> tuple[int, int]:
    """
    TeamGameLog gives us the queried team's ID and a matchup string like
    'CHI vs. DET' or 'CHI @ DET'.  We use home_team_id directly from the
    row's TEAM_ID and derive away from WL_HOME flag is unavailable here,
    so we mark both as the same team_id conservatively — caller fixes this.
    """
    return home_team_id, home_team_id


def ingest_team_game_log(conn, team_id: int, season: str) -> list[dict]:
    """
    Fetch TeamGameLog and upsert into games table.
    Returns list of game dicts for PBP ingestion.
    """
    from nba_api.stats.endpoints import teamgamelog

    logger.info("Fetching TeamGameLog team=%d season=%s …", team_id, season)
    endpoint = rate_limited_call(
        teamgamelog.TeamGameLog,
        team_id=team_id,
        season=season,
        season_type_all_star="Regular Season",
    )
    df = endpoint.get_data_frames()[0]

    games = []
    for _, row in df.iterrows():
        game_id = str(row["Game_ID"])
        matchup = str(row.get("MATCHUP", ""))
        is_home = "vs." in matchup  # 'CHI vs. DET' = home; 'CHI @ DET' = away

        game_row = {
            "game_id":      game_id,
            "season":       season,
            "game_date":    str(row.get("GAME_DATE", "")),
            "home_team_id": team_id if is_home else 0,
            "away_team_id": team_id if not is_home else 0,
            "home_score":   int(row["PTS"]) if is_home else None,
            "away_score":   int(row["PTS"]) if not is_home else None,
            "has_tracking": 0,
            "has_video":    0,
        }
        upsert_game(conn, game_row)
        games.append({"game_id": game_id, "season": season})

    logger.info("Upserted %d games for team %d", len(games), team_id)
    return games


def _build_pbp_row(game_id: str, event: dict) -> dict:
    """Map a PlayByPlayV3 event dict to a play_by_play table row."""
    clock_str = event.get("clock") or event.get("actionNumber") and None
    # PlayByPlayV3 uses 'clock' field in ISO 8601
    clock_raw = event.get("clock", "")

    # Safely coerce integer-like fields
    def _int(val):
        try:
            return int(val) if val is not None else None
        except (ValueError, TypeError):
            return None

    def _float(val):
        try:
            return float(val) if val is not None else None
        except (ValueError, TypeError):
            return None

    qualifiers = event.get("qualifiers", [])
    qualifiers_json = json.dumps(qualifiers) if isinstance(qualifiers, list) else "[]"

    return {
        "game_id":       game_id,
        "event_id":      _int(event.get("actionNumber")),
        "period":        _int(event.get("period")),
        "clock":         clock_raw,
        "clock_seconds": parse_clock(clock_raw),
        "action_type":   event.get("actionType"),
        "sub_type":      event.get("subType"),
        "qualifiers":    qualifiers_json,
        "player1_id":    _int(event.get("personId")),
        "player2_id":    _int(event.get("assistPersonId")),
        "team_id":       _int(event.get("teamId")),
        "shot_result":   event.get("shotResult"),
        "x_legacy":      _float(event.get("xLegacy")),
        "y_legacy":      _float(event.get("yLegacy")),
        "score_home":    _int(event.get("scoreHome")),
        "score_away":    _int(event.get("scoreAway")),
    }


def ingest_pbp(conn, game_id: str) -> int:
    """
    Fetch and insert play-by-play for one game.
    Returns number of events inserted.
    """
    from nba_api.stats.endpoints import playbyplayv3

    logger.info("  PBP game_id=%s …", game_id)
    try:
        endpoint = rate_limited_call(
            playbyplayv3.PlayByPlayV3,
            game_id=game_id,
        )
    except Exception as exc:
        logger.error("  PBP failed for %s: %s", game_id, exc)
        return 0

    df = endpoint.get_data_frames()[0]
    if df.empty:
        logger.warning("  No PBP rows for %s", game_id)
        return 0

    # Convert DataFrame rows to dicts
    rows = [_build_pbp_row(game_id, r.to_dict()) for _, r in df.iterrows()]
    # Filter out rows where event_id is None (malformed events)
    rows = [r for r in rows if r["event_id"] is not None]

    inserted = insert_pbp_rows(conn, rows)
    logger.info("  Inserted %d PBP events for %s", inserted, game_id)
    return inserted


def resolve_since_date(
    conn: sqlite3.Connection,
    since: str,
    season: str,
) -> str:
    """
    Translate a `--since` argument into a YYYY-MM-DD cutoff.
      'auto'    → MAX(game_date) for `season` from the DB, or season start if empty
      'today'   → today's date
      explicit  → returned as-is after a format check
    """
    if since == "auto":
        row = conn.execute(
            "SELECT MAX(game_date) FROM games WHERE season = ?", (season,),
        ).fetchone()
        if row and row[0]:
            return str(row[0])
        # Empty for this season — fall back to a conservative season-start date.
        start_year = int(season.split("-")[0])
        return f"{start_year}-10-01"
    if since == "today":
        return datetime.date.today().isoformat()
    # Explicit YYYY-MM-DD; let the user know if they typo it.
    datetime.date.fromisoformat(since)  # raises if malformed
    return since


def fetch_league_games_since(
    conn: sqlite3.Connection,
    since_date: str,
    season: str,
) -> list[dict]:
    """
    Fetch all league-wide games on or after `since_date` and upsert into
    `games`. Returns a list of {game_id, season} dicts for downstream PBP.
    """
    from nba_api.stats.endpoints import leaguegamelog

    logger.info("Fetching LeagueGameLog season=%s since=%s …", season, since_date)
    endpoint = rate_limited_call(
        leaguegamelog.LeagueGameLog,
        season=season,
        season_type_all_star="Regular Season",
        date_from_nullable=since_date,
    )
    df = endpoint.get_data_frames()[0]

    # Each game appears twice (one row per team). Collapse into a single
    # game row with home/away inferred from the MATCHUP string.
    by_game: dict[str, dict] = {}
    for _, row in df.iterrows():
        gid = str(row["GAME_ID"])
        team_id = int(row["TEAM_ID"])
        matchup = str(row.get("MATCHUP", ""))
        is_home = "vs." in matchup
        pts = int(row.get("PTS") or 0)

        slot = by_game.setdefault(gid, {
            "game_id":      gid,
            "season":       season,
            "game_date":    str(row.get("GAME_DATE", "")),
            "home_team_id": None,
            "away_team_id": None,
            "home_score":   None,
            "away_score":   None,
            "has_tracking": 0,
            "has_video":    0,
        })
        if is_home:
            slot["home_team_id"] = team_id
            slot["home_score"]   = pts
        else:
            slot["away_team_id"] = team_id
            slot["away_score"]   = pts

    complete = [g for g in by_game.values() if g["home_team_id"] and g["away_team_id"]]
    for g in complete:
        upsert_game(conn, g)

    logger.info("Upserted %d games (since %s)", len(complete), since_date)
    return [{"game_id": g["game_id"], "season": season} for g in complete]


def run_delta(season: str, since: str = "auto", pbp: bool = True) -> None:
    """League-wide catch-up of games newer than the DB (or `since`)."""
    init_db()
    conn = get_connection()
    conn.execute("PRAGMA foreign_keys = ON")
    cp = Checkpoint(CHECKPOINT_DIR / f"games_delta_{season}.json")
    done_ids: set[str] = set(cp.get("done_game_ids", []))

    try:
        cutoff = resolve_since_date(conn, since, season)
        logger.info("Delta cutoff: games on or after %s", cutoff)
        games = fetch_league_games_since(conn, cutoff, season)
        conn.commit()

        if pbp:
            pending = [g for g in games if g["game_id"] not in done_ids]
            logger.info("%d new games to process for PBP", len(pending))
            for g in pending:
                ingest_pbp(conn, g["game_id"])
                conn.commit()
                done_ids.add(g["game_id"])
                cp.set("done_game_ids", done_ids)
                cp.save()

        logger.info("Delta ingestion complete for season %s ✓", season)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def run(team_id: int, season: str, pbp: bool = True) -> None:
    init_db()
    cp = Checkpoint(CHECKPOINT_DIR / f"games_{team_id}_{season}.json")
    done_ids: set[str] = set(cp.get("done_game_ids", []))

    conn = get_connection()
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        games = ingest_team_game_log(conn, team_id, season)
        conn.commit()

        if pbp:
            pending = [g for g in games if g["game_id"] not in done_ids]
            logger.info("%d games to process for PBP (%d already done)",
                        len(pending), len(done_ids))

            for g in pending:
                game_id = g["game_id"]
                ingest_pbp(conn, game_id)
                conn.commit()
                done_ids.add(game_id)
                cp.set("done_game_ids", done_ids)
                cp.save()

        logger.info("Game ingestion complete for team %d season %s ✓", team_id, season)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest games + PBP")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--since",
        help="Delta mode: 'auto' (MAX(game_date) in DB) | 'today' | YYYY-MM-DD. "
             "Fetches all league games on or after the cutoff.",
    )
    mode.add_argument("--team-id", type=int,
                      help="Legacy mode: backfill one team's full season")
    parser.add_argument("--season", default="2024-25")
    parser.add_argument("--no-pbp", action="store_true",
                        help="Skip play-by-play, only ingest game log")
    args = parser.parse_args()

    if args.since:
        run_delta(season=args.season, since=args.since, pbp=not args.no_pbp)
    else:
        run(args.team_id, args.season, pbp=not args.no_pbp)
