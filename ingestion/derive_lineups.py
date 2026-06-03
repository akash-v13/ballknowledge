"""
ingestion/derive_lineups.py — Derive per-stint lineups (game_lineups) from PBP.

Each stint is a contiguous span where the same five players were on the
court for one team. Stints break on substitutions and at period boundaries.

Algorithm
---------
For each (game, team, period):
  1. Identify the starting 5 — for period 1, the first 5 distinct players
     appearing in non-substitution events for that team. For later periods,
     carry over the on-court set from the end of the prior period.
  2. Walk events chronologically (clock_seconds DESC). On each substitution
     for this team, toggle the player's membership in the on-court set
     (the player1_id of a sub event is the player whose status flips).
     Multiple subs at the same clock_seconds are grouped to avoid emitting
     zero-length stints.
  3. Each time the on-court set changes, close the open stint at the sub
     time and open a new one. End-of-period closes the final stint at 0.

Run
---
  python -m ingestion.derive_lineups --game-id 0022300740
  python -m ingestion.derive_lineups --season 2023-24
"""

import argparse
import json
import logging
import pathlib
import sqlite3
import sys
from typing import Iterable, Optional

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from db.database import get_connection, init_db, replace_game_lineups
from ingestion.utils import make_lineup_key

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)


SUB_ACTION = "substitution"
REGULATION_PERIOD_S = 720.0
OVERTIME_PERIOD_S = 300.0


def _period_length(period: int) -> float:
    return REGULATION_PERIOD_S if period <= 4 else OVERTIME_PERIOD_S


def _is_sub(event: dict) -> bool:
    at = (event.get("action_type") or "").lower()
    return at == SUB_ACTION


def _event_sort_key(event: dict) -> tuple:
    # Within a period, larger clock_seconds = earlier in time. Tie-break by
    # event_id so identical clock values keep their PBP order.
    cs = event.get("clock_seconds")
    if cs is None:
        cs = -1.0  # push unparseable to end
    return (-float(cs), int(event.get("event_id") or 0))


def identify_starters(events: list[dict], team_id: int) -> set[int]:
    """
    Return the first 5 distinct players appearing for this team in
    non-substitution events. Looks at both player1_id and player2_id so
    assist-only appearances still count.
    """
    seen: list[int] = []
    for e in events:
        if _is_sub(e):
            continue
        if e.get("team_id") != team_id:
            continue
        for key in ("player1_id", "player2_id"):
            pid = e.get(key)
            if pid is None:
                continue
            if pid not in seen:
                seen.append(pid)
                if len(seen) == 5:
                    return set(seen)
    return set(seen)


def derive_team_period_stints(
    events: list[dict],
    team_id: int,
    period: int,
    starting_lineup: set[int],
) -> tuple[list[dict], set[int]]:
    """
    Produce stints for one team in one period. Returns (stints, end_lineup)
    so the caller can chain into the next period.

    `events` should already be filtered to this period and sorted by
    `_event_sort_key`.
    """
    stints: list[dict] = []
    lineup = set(starting_lineup)
    stint_start = _period_length(period)

    i = 0
    n = len(events)
    while i < n:
        e = events[i]

        # Only this team's substitutions affect this team's lineup.
        if not (_is_sub(e) and e.get("team_id") == team_id):
            i += 1
            continue

        t = float(e["clock_seconds"]) if e.get("clock_seconds") is not None else 0.0

        # Group subs sharing this clock_seconds for this team — they collapse
        # into one lineup change.
        new_lineup = set(lineup)
        j = i
        while (j < n
               and _is_sub(events[j])
               and events[j].get("team_id") == team_id
               and events[j].get("clock_seconds") == e.get("clock_seconds")):
            pid = events[j].get("player1_id")
            if pid is not None:
                if pid in new_lineup:
                    new_lineup.discard(pid)
                else:
                    new_lineup.add(pid)
            j += 1

        if stint_start > t and len(lineup) == 5:
            stints.append({
                "team_id": team_id,
                "period": period,
                "start_clock_s": stint_start,
                "end_clock_s": t,
                "player_ids": json.dumps(sorted(lineup)),
                "lineup_key": make_lineup_key(list(lineup)),
            })
        stint_start = t
        lineup = new_lineup
        i = j

    # End of period — close the final stint.
    if stint_start > 0.0 and len(lineup) == 5:
        stints.append({
            "team_id": team_id,
            "period": period,
            "start_clock_s": stint_start,
            "end_clock_s": 0.0,
            "player_ids": json.dumps(sorted(lineup)),
            "lineup_key": make_lineup_key(list(lineup)),
        })

    return stints, lineup


def derive_game_stints(
    events: list[dict],
    home_team_id: int,
    away_team_id: int,
) -> list[dict]:
    """
    Pure function: derive all stints for one game. Returns rows ready for
    `replace_game_lineups`. `game_id` is not stamped here — the DB-facing
    wrapper adds it.
    """
    by_period: dict[int, list[dict]] = {}
    for e in events:
        p = e.get("period")
        if p is None:
            continue
        by_period.setdefault(int(p), []).append(e)

    out: list[dict] = []
    prev_lineup: dict[int, set[int]] = {home_team_id: set(), away_team_id: set()}

    for period in sorted(by_period.keys()):
        period_events = sorted(by_period[period], key=_event_sort_key)

        for team_id in (home_team_id, away_team_id):
            if prev_lineup[team_id] and len(prev_lineup[team_id]) == 5:
                starters = prev_lineup[team_id]
            else:
                starters = identify_starters(period_events, team_id)

            if len(starters) != 5:
                logger.debug(
                    "Could not identify 5 starters for team=%d period=%d "
                    "(found %d) — skipping period",
                    team_id, period, len(starters),
                )
                continue

            stints, end_lineup = derive_team_period_stints(
                period_events, team_id, period, starters
            )
            out.extend(stints)
            prev_lineup[team_id] = end_lineup

    return out


# ---------------------------------------------------------------------------
# DB-facing layer
# ---------------------------------------------------------------------------

def _fetch_game_pbp(conn: sqlite3.Connection, game_id: str) -> list[dict]:
    rows = conn.execute(
        """
        SELECT event_id, period, clock_seconds, action_type, sub_type,
               player1_id, player2_id, team_id
        FROM play_by_play
        WHERE game_id = ?
        """,
        (game_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def _fetch_game_teams(
    conn: sqlite3.Connection, game_id: str
) -> Optional[tuple[int, int]]:
    row = conn.execute(
        "SELECT home_team_id, away_team_id FROM games WHERE game_id = ?",
        (game_id,),
    ).fetchone()
    if row is None:
        return None
    return int(row["home_team_id"]), int(row["away_team_id"])


def backfill_possession_lineups(conn: sqlite3.Connection, game_id: str) -> int:
    """
    For every possession on this game that lacks a lineup_key, look up the
    stint covering its `start_clock_s` for each team and fill it in.
    Returns the number of possession rows updated.

    Bulk-ingested pbpstats possessions write NULL lineup keys because
    `derive_lineups` runs separately; this back-fill closes that gap so the
    matchup model has both keys to train on.
    """
    rows = conn.execute(
        """
        SELECT possession_id, period, start_clock_s,
               offense_team_id, defense_team_id,
               offense_lineup_key, defense_lineup_key
        FROM possession_events
        WHERE game_id = ?
          AND (offense_lineup_key IS NULL OR defense_lineup_key IS NULL)
        """,
        (game_id,),
    ).fetchall()

    if not rows:
        return 0

    def _lookup(team_id: int, period: int, clock_s: float) -> Optional[str]:
        r = conn.execute(
            """
            SELECT lineup_key FROM game_lineups
            WHERE game_id = ?
              AND team_id = ?
              AND period = ?
              AND start_clock_s >= ?
              AND end_clock_s <= ?
            LIMIT 1
            """,
            (game_id, team_id, period, clock_s, clock_s),
        ).fetchone()
        return r["lineup_key"] if r else None

    updated = 0
    for poss in rows:
        off_key = poss["offense_lineup_key"] or _lookup(
            poss["offense_team_id"], poss["period"], poss["start_clock_s"]
        )
        def_key = poss["defense_lineup_key"] or _lookup(
            poss["defense_team_id"], poss["period"], poss["start_clock_s"]
        )
        if off_key == poss["offense_lineup_key"] and def_key == poss["defense_lineup_key"]:
            continue   # nothing changed for this row
        conn.execute(
            "UPDATE possession_events "
            "SET offense_lineup_key = ?, defense_lineup_key = ? "
            "WHERE possession_id = ?",
            (off_key, def_key, poss["possession_id"]),
        )
        updated += 1
    return updated


def derive_for_game(conn: sqlite3.Connection, game_id: str) -> int:
    """Derive and persist stints for one game. Returns rows written."""
    teams = _fetch_game_teams(conn, game_id)
    if teams is None:
        logger.warning("Game %s not found in games table — skipping", game_id)
        return 0

    events = _fetch_game_pbp(conn, game_id)
    if not events:
        logger.warning("No PBP for game %s — skipping", game_id)
        return 0

    rows = derive_game_stints(events, teams[0], teams[1])
    for r in rows:
        r["game_id"] = game_id

    written = replace_game_lineups(conn, game_id, rows)

    # Newly-derived stints unlock lineup attachment for any possessions that
    # were inserted earlier (e.g. by ingest_bulk pbpstats) without keys.
    backfilled = backfill_possession_lineups(conn, game_id)
    if backfilled:
        logger.info(
            "game=%s — wrote %d stints, back-filled %d possession lineup keys",
            game_id, written, backfilled,
        )
    else:
        logger.info("game=%s — wrote %d stints", game_id, written)
    return written


def derive_for_season(conn: sqlite3.Connection, season: str) -> dict:
    """Derive stints for every game in the season. Returns summary dict."""
    games = conn.execute(
        "SELECT game_id FROM games WHERE season = ?", (season,)
    ).fetchall()

    total_games = 0
    total_stints = 0
    for row in games:
        gid = row["game_id"]
        try:
            n = derive_for_game(conn, gid)
            conn.commit()
            total_games += 1
            total_stints += n
        except Exception as exc:
            conn.rollback()
            logger.error("Failed deriving stints for %s: %s", gid, exc)

    summary = {"games": total_games, "stints": total_stints, "season": season}
    logger.info("Season %s complete — %d games, %d stints", season, total_games, total_stints)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Derive game_lineups from PBP")
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--game-id", help="Single game to process")
    g.add_argument("--season",  help="Season (e.g. 2023-24) — process all games")
    args = parser.parse_args()

    init_db()
    conn = get_connection()
    try:
        if args.game_id:
            derive_for_game(conn, args.game_id)
            conn.commit()
        else:
            derive_for_season(conn, args.season)
    finally:
        conn.close()
