"""
ingestion/derive_possessions.py — Derive possession_events from PBP + game_lineups.

Each possession is a span of one team holding the ball. Boundaries:
  - Made FG (next possession is opponent)
  - Defensive rebound after a missed shot
  - Turnover
  - End of period
  - Made last free throw of a sequence

And-1 handling
--------------
When a possession closes on a made FG and the next non-sub/non-foul event
is a FT for the same offensive team, the FT points are folded into the
just-closed possession instead of opening a phantom one.

Play-type heuristic
-------------------
PBP `qualifiers` (JSON array of tags from the NBA stats API) and `sub_type`
are mapped to the Synergy taxonomy. The mapping is deliberately
conservative — when no signal matches, `play_type` stays NULL.
`play_type_source` is `'pbp_inferred'` for everything this deriver writes.

Run
---
  python -m ingestion.derive_possessions --game-id 0022300740
  python -m ingestion.derive_possessions --season 2023-24
"""

import argparse
import json
import logging
import pathlib
import re
import sqlite3
import sys
from typing import Optional

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from db.database import get_connection, init_db, replace_possession_events

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Qualifier-tag → Synergy play-type. Order matters: first match wins.
QUALIFIER_PLAY_TYPE: list[tuple[str, str]] = [
    ("fastbreak",   "Transition"),
    ("transition",  "Transition"),
    ("pickandroll", "PRBallHandler"),
    ("isolation",   "Isolation"),
    ("postup",      "Postup"),
    ("post-up",     "Postup"),
    ("spotup",      "Spotup"),
    ("spot-up",     "Spotup"),
    ("handoff",     "Handoff"),
    ("offscreen",   "OffScreen"),
    ("cut",         "Cut"),
    ("putback",     "OffRebound"),
    ("secondchance","OffRebound"),
]

# sub_type fallback patterns (regex against lowercased sub_type)
SUB_TYPE_PLAY_TYPE: list[tuple[re.Pattern, str]] = [
    (re.compile(r"hook"),                      "Postup"),
    (re.compile(r"fadeaway|fade away"),        "Postup"),
    (re.compile(r"driving"),                   "PRBallHandler"),
    (re.compile(r"pull[- ]?up"),               "Isolation"),
    (re.compile(r"step[- ]?back"),             "Isolation"),
    (re.compile(r"catch[- ]?and[- ]?shoot"),   "Spotup"),
    (re.compile(r"jump shot"),                 "Spotup"),
    (re.compile(r"alley[- ]?oop"),             "Cut"),
    (re.compile(r"tip[- ]?in|put[- ]?back"),   "OffRebound"),
]

# "Free Throw 2 of 2", "Free Throw 1 of 1", etc.
_FT_OF_RE = re.compile(r"(\d+)\s*of\s*(\d+)", re.IGNORECASE)


def _is_last_ft(sub_type: Optional[str]) -> bool:
    if not sub_type:
        return True  # default to terminating if we can't tell
    s = sub_type.lower()
    if "technical" in s or "flagrant" in s:
        return True
    m = _FT_OF_RE.search(s)
    if not m:
        return True
    return m.group(1) == m.group(2)


def _classify_play_type(qualifiers_json: Optional[str], sub_type: Optional[str]) -> Optional[str]:
    if qualifiers_json:
        try:
            tags = [t.lower() for t in json.loads(qualifiers_json) if isinstance(t, str)]
        except (json.JSONDecodeError, TypeError):
            tags = []
        joined = " ".join(tags)
        for needle, play_type in QUALIFIER_PLAY_TYPE:
            if needle in joined:
                return play_type
    if sub_type:
        s = sub_type.lower()
        for pat, play_type in SUB_TYPE_PLAY_TYPE:
            if pat.search(s):
                return play_type
    return None


def _action(event: dict) -> str:
    return (event.get("action_type") or "").lower()


def _event_sort_key(event: dict) -> tuple:
    cs = event.get("clock_seconds")
    if cs is None:
        cs = -1.0
    return (int(event.get("period") or 0), -float(cs), int(event.get("event_id") or 0))


# ---------------------------------------------------------------------------
# Pure segmentation
# ---------------------------------------------------------------------------

def derive_game_possessions(
    events: list[dict],
    home_team_id: int,
    away_team_id: int,
) -> list[dict]:
    """
    Walk PBP events for one game and emit a list of possession dicts.
    Pure function — no DB, no game_id stamping.
    """
    teams = {home_team_id, away_team_id}
    sorted_events = sorted(events, key=_event_sort_key)

    closed: list[dict] = []
    current: Optional[dict] = None
    recent_closed: Optional[dict] = None  # the last possession that closed on a made FG/last-FT

    def _open(team_id: int, event: dict) -> None:
        nonlocal current, recent_closed
        if team_id not in teams:
            return
        defense = away_team_id if team_id == home_team_id else home_team_id
        current = {
            "offense_team_id": team_id,
            "defense_team_id": defense,
            "period": int(event["period"]),
            "start_clock_s": float(event["clock_seconds"]) if event.get("clock_seconds") is not None else 0.0,
            "end_clock_s": 0.0,
            "play_type": _classify_play_type(event.get("qualifiers"), event.get("sub_type")),
            "play_type_source": "pbp_inferred",
            "outcome": None,
            "points": 0,
            "terminal_event_id": None,
        }

    def _close(outcome: str, event: dict, points_override: Optional[int] = None) -> None:
        nonlocal current, recent_closed
        if current is None:
            return
        current["end_clock_s"] = float(event["clock_seconds"]) if event.get("clock_seconds") is not None else 0.0
        current["outcome"] = outcome
        current["terminal_event_id"] = int(event.get("event_id")) if event.get("event_id") is not None else None
        if points_override is not None:
            current["points"] = points_override
        # Re-classify play_type using the terminal event if we never picked one up at start.
        if current["play_type"] is None:
            current["play_type"] = _classify_play_type(
                event.get("qualifiers"), event.get("sub_type")
            )
        closed.append(current)
        recent_closed = current if outcome.startswith("made_") else None
        current = None

    for e in sorted_events:
        action = _action(e)

        if action == "substitution":
            continue
        if action == "period":
            # End-of-period marker. Close any open possession at clock 0.
            if current is not None:
                fake = dict(e)
                fake["clock_seconds"] = 0.0
                _close("period_end", fake)
            recent_closed = None
            continue

        team = e.get("team_id")

        if action in ("2pt", "3pt"):
            if current is None:
                _open(team, e)
            elif team != current["offense_team_id"]:
                # Lost-ball transition we didn't catch via an explicit turnover.
                _close("unknown_transition", e)
                _open(team, e)
            if current is None:
                continue
            if (e.get("shot_result") or "").lower() == "made":
                points = 3 if action == "3pt" else 2
                current["points"] += points
                _close(f"made_{points}", e)
            # Missed shot — wait for rebound.
            recent_closed = None if recent_closed and recent_closed is not closed[-1] else recent_closed
            continue

        if action == "rebound":
            if current is None:
                continue
            if team == current["offense_team_id"]:
                # Offensive rebound — possession continues.
                continue
            _close("missed", e)
            continue

        if action == "turnover":
            if current is None:
                _open(team, e)
            if current is not None:
                _close("turnover", e)
            recent_closed = None
            continue

        if action in ("freethrow", "free throw"):
            is_last = _is_last_ft(e.get("sub_type"))
            made = (e.get("shot_result") or "").lower() == "made"

            # And-1: just-closed possession was a made FG by the same team.
            if (current is None
                    and recent_closed is not None
                    and team == recent_closed["offense_team_id"]):
                if made:
                    recent_closed["points"] += 1
                    pts = recent_closed["points"]
                    recent_closed["outcome"] = "made_3" if pts >= 3 else "made_2"
                if is_last:
                    recent_closed = None
                continue

            # Normal FT-ends-possession path.
            if current is None:
                _open(team, e)
            elif team != current["offense_team_id"]:
                _close("unknown_transition", e)
                _open(team, e)
            if current is None:
                continue

            if made:
                current["points"] += 1

            if is_last:
                if made:
                    # Categorize by accumulated points.
                    pts = current["points"]
                    outcome = "made_2" if pts == 2 else "made_3" if pts >= 3 else "made_ft"
                    _close(outcome, e)
                # Missed last FT — wait for rebound, like a missed FG.
            continue

        if action == "foul":
            # Fouls don't end possessions on their own, and they don't break
            # an and-1 chain — recent_closed stays alive across them.
            continue

        # Anything else (jumpball, violation, timeout, ejection): no-op.
        # Don't reset recent_closed for these — but a non-FT, non-foul,
        # non-sub event after the made shot means there's no and-1 coming.
        if action not in ("substitution", "freethrow", "foul"):
            recent_closed = None

    # End of game — close anything dangling.
    if current is not None:
        last_event = sorted_events[-1] if sorted_events else {"clock_seconds": 0.0, "event_id": None}
        _close("period_end", last_event)

    # Drop possessions with no recognizable outcome and zero meaningful span.
    return [p for p in closed if p["outcome"] is not None]


# ---------------------------------------------------------------------------
# Lineup attachment
# ---------------------------------------------------------------------------

def attach_lineup_keys(
    possessions: list[dict],
    game_id: str,
    conn: sqlite3.Connection,
) -> int:
    """
    Mutate possessions to add `offense_lineup_key` / `defense_lineup_key`
    by querying `game_lineups`. Returns the count successfully attached on
    both sides.
    """
    matched = 0
    for poss in possessions:
        for role, team_field in (("offense", "offense_team_id"),
                                  ("defense", "defense_team_id")):
            row = conn.execute(
                """
                SELECT lineup_key FROM game_lineups
                WHERE game_id = ?
                  AND team_id = ?
                  AND period = ?
                  AND start_clock_s >= ?
                  AND end_clock_s <= ?
                LIMIT 1
                """,
                (game_id, poss[team_field], poss["period"], poss["start_clock_s"], poss["start_clock_s"]),
            ).fetchone()
            poss[f"{role}_lineup_key"] = row["lineup_key"] if row else None
        if poss.get("offense_lineup_key") and poss.get("defense_lineup_key"):
            matched += 1
    return matched


# ---------------------------------------------------------------------------
# DB-facing layer
# ---------------------------------------------------------------------------

def _fetch_game_pbp(conn: sqlite3.Connection, game_id: str) -> list[dict]:
    rows = conn.execute(
        """
        SELECT event_id, period, clock_seconds, action_type, sub_type,
               qualifiers, player1_id, player2_id, team_id, shot_result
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


def derive_for_game(
    conn: sqlite3.Connection, game_id: str, force: bool = False,
) -> int:
    """
    Derive and persist possessions for one game. Returns rows written.

    pbpstats precedence: if `possession_events` already has rows for this
    game with `play_type_source = 'pbpstats'`, the heuristic deriver is a
    strict downgrade — skip unless `force=True`.
    """
    if not force:
        existing = conn.execute(
            "SELECT COUNT(*) FROM possession_events "
            "WHERE game_id = ? AND play_type_source = 'pbpstats'",
            (game_id,),
        ).fetchone()[0]
        if existing > 0:
            logger.info(
                "game=%s — %d pbpstats possessions present; skipping heuristic deriver "
                "(use --force to override)",
                game_id, existing,
            )
            return 0

    teams = _fetch_game_teams(conn, game_id)
    if teams is None:
        logger.warning("Game %s not found in games table — skipping", game_id)
        return 0

    events = _fetch_game_pbp(conn, game_id)
    if not events:
        logger.warning("No PBP for game %s — skipping", game_id)
        return 0

    possessions = derive_game_possessions(events, teams[0], teams[1])
    matched = attach_lineup_keys(possessions, game_id, conn)
    for p in possessions:
        p["game_id"] = game_id

    written = replace_possession_events(conn, game_id, possessions)
    logger.info(
        "game=%s — wrote %d possessions (%d with both lineup keys)",
        game_id, written, matched,
    )
    return written


def derive_for_season(
    conn: sqlite3.Connection, season: str, force: bool = False,
) -> dict:
    games = conn.execute(
        "SELECT game_id FROM games WHERE season = ?", (season,)
    ).fetchall()

    total_games = 0
    total_poss = 0
    for row in games:
        gid = row["game_id"]
        try:
            n = derive_for_game(conn, gid, force=force)
            conn.commit()
            total_games += 1
            total_poss += n
        except Exception as exc:
            conn.rollback()
            logger.error("Failed deriving possessions for %s: %s", gid, exc)

    summary = {"games": total_games, "possessions": total_poss, "season": season}
    logger.info(
        "Season %s complete — %d games, %d possessions",
        season, total_games, total_poss,
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Derive possession_events from PBP")
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--game-id", help="Single game to process")
    g.add_argument("--season",  help="Season (e.g. 2023-24) — process all games")
    parser.add_argument(
        "--force", action="store_true",
        help="Overwrite even when pbpstats data already exists for the game",
    )
    args = parser.parse_args()

    init_db()
    conn = get_connection()
    try:
        if args.game_id:
            derive_for_game(conn, args.game_id, force=args.force)
            conn.commit()
        else:
            derive_for_season(conn, args.season, force=args.force)
    finally:
        conn.close()
