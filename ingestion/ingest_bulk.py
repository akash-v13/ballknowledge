"""
ingestion/ingest_bulk.py — Bulk ingestion of pre-collected NBA archives.

Reads `.tar.xz` archives from `data/bulk/` (sourced from
github.com/shufinskiy/nba_data, Apache-2.0) and loads them into the
existing schema. Designed to be additive — none of these adapters mutate
data sourced by `ingest_games.py` / `ingest_analytics.py`. Sources are
tagged so downstream consumers (and FeatureStore) can opt-in by source.

Datasets handled
----------------
  nbastatsv3 → play_by_play              (drop-in for nba_api PBP V3)
  pbpstats   → possession_events         (play_type_source='pbpstats')
  datanba    → tracking_moments          (source='data_nba_event')
  shotdetail → shot_charts (new table)
  matchups   → player_matchups (new table)

All adapters are idempotent at the (game_id) grain — re-running replaces
the previous bulk-derived rows for that game without touching anything
ingested from other sources.

Run
---
  python -m ingestion.ingest_bulk --dataset nbastatsv3 --season 2024-25
  python -m ingestion.ingest_bulk --dataset all        --season 2023-24
"""

import argparse
import csv
import json
import logging
import pathlib
import sqlite3
import sys
import tarfile
from typing import Iterable, Optional

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from db.database import (
    get_connection, init_db,
    upsert_team, upsert_player, upsert_game,
    insert_pbp_rows,
    replace_possession_events,
    replace_tracking_moments_by_source,
    replace_shot_charts, replace_player_matchups,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

BULK_DIR = pathlib.Path(__file__).parent.parent / "data" / "bulk"

DATASETS = ("nbastatsv3", "pbpstats", "datanba", "shotdetail", "matchups")


# ---------------------------------------------------------------------------
# Season / game-id conversion
# ---------------------------------------------------------------------------

def season_to_year(season: str) -> int:
    """'2024-25' → 2024. Only the starting year matters for the bulk filename."""
    return int(season.split("-")[0])


def year_to_season(year: int) -> str:
    """2024 → '2024-25'."""
    return f"{year}-{(year + 1) % 100:02d}"


def pad_game_id(raw: str | int) -> str:
    """Bulk archives drop the leading zeros: '22400001' → '0022400001'."""
    s = str(raw).strip()
    return s.zfill(10)


# ---------------------------------------------------------------------------
# Archive cache
# ---------------------------------------------------------------------------

def archive_path(dataset: str, season: str) -> pathlib.Path:
    year = season_to_year(season)
    return BULK_DIR / f"{dataset}_{year}.tar.xz"


def extracted_csv(dataset: str, season: str) -> Optional[pathlib.Path]:
    """
    Return path to the extracted CSV (extracting on demand, caching alongside
    the archive). Returns None if the archive isn't on disk.
    """
    archive = archive_path(dataset, season)
    if not archive.exists():
        return None

    cache_dir = BULK_DIR / "_extracted"
    cache_dir.mkdir(exist_ok=True)
    expected_csv = cache_dir / f"{dataset}_{season_to_year(season)}.csv"

    if expected_csv.exists():
        return expected_csv

    logger.info("Extracting %s …", archive.name)
    with tarfile.open(archive, mode="r:xz") as tar:
        members = [m for m in tar.getmembers() if m.isfile() and m.name.endswith(".csv")]
        if not members:
            raise RuntimeError(f"No .csv member in {archive.name}")
        member = members[0]
        # Stream straight to the cache path; defend against path traversal.
        target_name = pathlib.Path(member.name).name
        member.name = target_name
        tar.extract(member, path=cache_dir)
        actual = cache_dir / target_name
        if actual != expected_csv:
            actual.rename(expected_csv)
    return expected_csv


def iter_csv_rows(path: pathlib.Path) -> Iterable[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            yield row


# ---------------------------------------------------------------------------
# Lightweight upsert helpers — keep adapters independent of ingestion order
# ---------------------------------------------------------------------------

def _coerce_int(v) -> Optional[int]:
    if v is None or v == "":
        return None
    try:
        return int(float(v))
    except (ValueError, TypeError):
        return None


def _coerce_float(v) -> Optional[float]:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def _ensure_team(conn: sqlite3.Connection, team_id: int, abbreviation: str = "", name: str = "") -> None:
    """Insert a stub team row if missing. Reference data may be backfilled later."""
    if not team_id:
        return
    row = conn.execute("SELECT 1 FROM teams WHERE team_id = ?", (team_id,)).fetchone()
    if row:
        return
    upsert_team(conn, {
        "team_id": team_id,
        "abbreviation": abbreviation or f"T{team_id}",
        "full_name":    name or f"Team {team_id}",
        "conference":   None,
        "division":     None,
    })


def _ensure_player(conn: sqlite3.Connection, player_id: int, name: str = "", position: str = "") -> None:
    if not player_id:
        return
    row = conn.execute("SELECT 1 FROM players WHERE player_id = ?", (player_id,)).fetchone()
    if row:
        return
    first, _, last = (name or f"Player {player_id}").partition(" ")
    upsert_player(conn, {
        "player_id":  player_id,
        "first_name": first or "Unknown",
        "last_name":  last  or str(player_id),
        "is_active":  1,
        "height_in":  None,
        "weight_lb":  None,
        "position":   position or None,
    })


def _ensure_game(
    conn: sqlite3.Connection,
    game_id: str,
    season: str,
    home_team_id: Optional[int] = None,
    away_team_id: Optional[int] = None,
    game_date: Optional[str] = None,
) -> None:
    """
    Insert/upgrade a `games` row. If home/away aren't known, store both as
    the same team_id placeholder — the shotdetail adapter (which knows HTM/VTM)
    is the canonical fixer.
    """
    if not game_id:
        return
    existing = conn.execute(
        "SELECT home_team_id, away_team_id, game_date FROM games WHERE game_id = ?",
        (game_id,),
    ).fetchone()

    home = home_team_id or (existing["home_team_id"] if existing else None) or 0
    away = away_team_id or (existing["away_team_id"] if existing else None) or home
    if not home:
        return  # can't satisfy NOT NULL — skip until a better source comes along
    upsert_game(conn, {
        "game_id":      game_id,
        "season":       season,
        "game_date":    game_date or (existing["game_date"] if existing else "1970-01-01"),
        "home_team_id": home,
        "away_team_id": away or home,
        "home_score":   None,
        "away_score":   None,
        "has_tracking": 0,
        "has_video":    0,
    })


# ---------------------------------------------------------------------------
# Adapter: nbastatsv3 → play_by_play
# ---------------------------------------------------------------------------

def _coerce_id(v) -> Optional[int]:
    """Like _coerce_int but normalises 0 → None (bulk PBP uses 0 as 'no entity')."""
    n = _coerce_int(v)
    return n if n else None


def _row_nbastatsv3_to_pbp(row: dict, game_id: str) -> dict:
    return {
        "game_id":       game_id,
        "event_id":      _coerce_int(row.get("actionNumber")),
        "period":        _coerce_int(row.get("period")),
        "clock":         row.get("clock") or None,
        "clock_seconds": None,  # parsed separately below
        "action_type":   row.get("actionType") or None,
        "sub_type":      row.get("subType") or None,
        "qualifiers":    "[]",  # bulk format omits this column
        "player1_id":    _coerce_id(row.get("personId")),
        "player2_id":    None,  # bulk format omits assistPersonId
        "team_id":       _coerce_id(row.get("teamId")),
        "shot_result":   row.get("shotResult") or None,
        "x_legacy":      _coerce_float(row.get("xLegacy")),
        "y_legacy":      _coerce_float(row.get("yLegacy")),
        "score_home":    _coerce_int(row.get("scoreHome")),
        "score_away":    _coerce_int(row.get("scoreAway")),
    }


def ingest_nbastatsv3(conn: sqlite3.Connection, season: str) -> dict:
    """Bulk-load PBP for every game in this season. Returns summary."""
    from ingestion.utils import parse_clock  # late import to avoid cycle on load

    csv_path = extracted_csv("nbastatsv3", season)
    if csv_path is None:
        logger.warning("No nbastatsv3 archive for %s on disk — skipping", season)
        return {"games": 0, "events": 0}

    teams_seen: set[int] = set()
    by_game: dict[str, list[dict]] = {}
    game_team_pairs: dict[str, set[int]] = {}

    for row in iter_csv_rows(csv_path):
        gid = pad_game_id(row.get("gameId") or "0")
        if not gid or gid == "0000000000":
            continue

        team_id = _coerce_int(row.get("teamId"))
        tricode = row.get("teamTricode") or ""
        if team_id and team_id != 0:
            _ensure_team(conn, team_id, tricode)
            teams_seen.add(team_id)
            game_team_pairs.setdefault(gid, set()).add(team_id)

        person_id = _coerce_int(row.get("personId"))
        if person_id and person_id != 0:
            _ensure_player(conn, person_id, row.get("playerName") or "")

        rec = _row_nbastatsv3_to_pbp(row, gid)
        rec["clock_seconds"] = parse_clock(rec["clock"])
        if rec["event_id"] is None:
            continue
        by_game.setdefault(gid, []).append(rec)

    # Stub games rows so the FK on play_by_play.game_id is satisfied.
    for gid, ids in game_team_pairs.items():
        ids = sorted(t for t in ids if t)
        home = ids[0] if ids else None
        away = ids[1] if len(ids) > 1 else home
        _ensure_game(conn, gid, season, home_team_id=home, away_team_id=away)

    total_events = 0
    for gid, rows in by_game.items():
        try:
            inserted = insert_pbp_rows(conn, rows)
            total_events += inserted
        except sqlite3.IntegrityError as exc:
            logger.warning("Skipping game %s due to FK error: %s", gid, exc)
            conn.rollback()
            continue
    conn.commit()

    summary = {"games": len(by_game), "events": total_events, "season": season}
    logger.info("nbastatsv3 %s — %d games, %d events", season, len(by_game), total_events)
    return summary


# ---------------------------------------------------------------------------
# Adapter: pbpstats → possession_events
# ---------------------------------------------------------------------------

_PBPSTATS_TIME_RE = (lambda s: tuple(int(x) for x in s.split(":")) if s else (0, 0))


def _pbpstats_time_to_seconds(t: str) -> Optional[float]:
    """'00:21' → 21.0 (minutes:seconds remaining in period)."""
    if not t:
        return None
    parts = t.split(":")
    try:
        if len(parts) == 2:
            return float(parts[0]) * 60 + float(parts[1])
        if len(parts) == 1:
            return float(parts[0])
    except ValueError:
        return None
    return None


def _pbpstats_outcome(events_text: str, fg2m: int, fg3m: int, fta_made: int, turnovers: int) -> tuple[str, int]:
    """Boil down per-possession event text + counters into (outcome, points)."""
    pts = fg2m * 2 + fg3m * 3 + fta_made
    if turnovers > 0 and pts == 0:
        return "turnover", 0
    if fg3m > 0:
        return "made_3", pts
    if fg2m > 0:
        return "made_2", pts
    if fta_made > 0:
        return "made_ft", pts
    if "MISS" in (events_text or ""):
        return "missed", 0
    return "no_shot", 0


def ingest_pbpstats(conn: sqlite3.Connection, season: str) -> dict:
    """
    Load possession-level pbpstats rows. Multiple raw rows per possession
    (one per event) are deduped to one row per (game, period, start, end).
    """
    csv_path = extracted_csv("pbpstats", season)
    if csv_path is None:
        logger.warning("No pbpstats archive for %s on disk — skipping", season)
        return {"games": 0, "possessions": 0}

    # Build a tricode → team_id map from teams already in the DB.
    tri_to_id = {row["abbreviation"]: row["team_id"]
                 for row in conn.execute("SELECT team_id, abbreviation FROM teams")}

    # Group by possession key, accumulating counters across the multi-row form.
    possessions: dict[tuple, dict] = {}

    for row in iter_csv_rows(csv_path):
        gid = pad_game_id(row.get("GAMEID") or "0")
        period = _coerce_int(row.get("PERIOD"))
        start = _pbpstats_time_to_seconds(row.get("STARTTIME"))
        end   = _pbpstats_time_to_seconds(row.get("ENDTIME"))
        if not gid or period is None or start is None or end is None:
            continue
        key = (gid, period, start, end)

        if key not in possessions:
            possessions[key] = {
                "game_id": gid,
                "period":  period,
                "start_clock_s": start,
                "end_clock_s":   end,
                "opponent":  row.get("OPPONENT") or "",
                "fg2a": _coerce_int(row.get("FG2A")) or 0,
                "fg2m": _coerce_int(row.get("FG2M")) or 0,
                "fg3a": _coerce_int(row.get("FG3A")) or 0,
                "fg3m": _coerce_int(row.get("FG3M")) or 0,
                "oreb": _coerce_int(row.get("OFFENSIVEREBOUNDS")) or 0,
                "tov":  _coerce_int(row.get("TURNOVERS")) or 0,
                "shooting_fouls": _coerce_int(row.get("SHOOTINGFOULSDRAWN")) or 0,
                "start_type": row.get("STARTTYPE") or None,
                "video_url":  row.get("URL") or None,
                "events_text": row.get("EVENTS") or "",
                "game_date":  row.get("GAMEDATE") or None,
            }
        # else: same possession, additional event row — counters already match
        # (pbpstats repeats per-possession totals on every sub-row).

    # Group by game and persist.
    by_game: dict[str, list[dict]] = {}
    skipped_games: set[str] = set()

    for key, p in possessions.items():
        gid = p["game_id"]
        defense_tricode = p["opponent"]
        defense_team_id = tri_to_id.get(defense_tricode)
        if defense_team_id is None:
            skipped_games.add(gid)
            continue

        game_row = conn.execute(
            "SELECT home_team_id, away_team_id FROM games WHERE game_id = ?", (gid,),
        ).fetchone()
        if game_row is None:
            skipped_games.add(gid)
            continue

        team_ids = {game_row["home_team_id"], game_row["away_team_id"]}
        team_ids.discard(defense_team_id)
        if len(team_ids) != 1:
            # Game exists but its two teams aren't disambiguated yet
            # (probably the placeholder where home==away). Skip until a
            # better metadata source has run.
            skipped_games.add(gid)
            continue
        offense_team_id = next(iter(team_ids))

        outcome, points = _pbpstats_outcome(
            p["events_text"], p["fg2m"], p["fg3m"], 0, p["tov"]
        )
        # FT-made not tracked separately by pbpstats counters; conservative.

        by_game.setdefault(gid, []).append({
            "game_id":            gid,
            "offense_team_id":    offense_team_id,
            "defense_team_id":    defense_team_id,
            "period":             p["period"],
            "start_clock_s":      p["start_clock_s"],
            "end_clock_s":        p["end_clock_s"],
            "offense_lineup_key": None,
            "defense_lineup_key": None,
            "play_type":          None,         # pbpstats lacks Synergy taxonomy
            "play_type_source":   "pbpstats",
            "outcome":            outcome,
            "points":             points,
            "terminal_event_id":  None,
            "start_type":         p["start_type"],
            "video_url":          p["video_url"],
        })

    written = 0
    for gid, rows in by_game.items():
        try:
            written += replace_possession_events(conn, gid, rows)
        except sqlite3.IntegrityError as exc:
            logger.warning("Skipping pbpstats game %s due to FK error: %s", gid, exc)
            conn.rollback()
    conn.commit()

    if skipped_games:
        logger.warning(
            "pbpstats %s — skipped %d games (no game metadata or unknown opponent tricode). "
            "Run nbastatsv3 + shotdetail first.", season, len(skipped_games),
        )

    summary = {"games": len(by_game), "possessions": written, "season": season}
    logger.info("pbpstats %s — %d games, %d possessions written", season, len(by_game), written)
    return summary


# ---------------------------------------------------------------------------
# Adapter: datanba → tracking_moments (per-event coordinates)
# ---------------------------------------------------------------------------

def ingest_datanba(conn: sqlite3.Connection, season: str) -> dict:
    """
    Load per-event court coordinates as `tracking_moments` rows tagged
    `source='data_nba_event'`. Not 25Hz like SportVU — one moment per
    PBP event with a known location.
    """
    csv_path = extracted_csv("datanba", season)
    if csv_path is None:
        logger.warning("No datanba archive for %s on disk — skipping", season)
        return {"games": 0, "moments": 0}

    by_game: dict[str, list[dict]] = {}
    games_seen: set[str] = set()

    for row in iter_csv_rows(csv_path):
        gid = pad_game_id(row.get("GAME_ID") or "0")
        if not gid or gid == "0000000000":
            continue
        games_seen.add(gid)

        loc_x = _coerce_float(row.get("locX"))
        loc_y = _coerce_float(row.get("locY"))
        if loc_x is None or loc_y is None:
            continue
        # Skip non-spatial markers (period start = locX=0, locY=-80 placeholder).
        etype = _coerce_int(row.get("etype"))
        if etype in (12, 13, 18):  # period start / period end / replay
            continue

        period = _coerce_int(row.get("PERIOD"))
        evt    = _coerce_int(row.get("evt"))
        pid    = _coerce_int(row.get("pid")) or -1
        tid    = _coerce_int(row.get("tid")) or -1
        cl_str = row.get("cl") or ""

        # cl is "MM:SS" remaining; convert to seconds
        cs = _pbpstats_time_to_seconds(cl_str)

        by_game.setdefault(gid, []).append({
            "game_id":    gid,
            "event_id":   evt or 0,
            "period":     period or 1,
            "game_clock": cs if cs is not None else 0.0,
            "shot_clock": None,
            "player_id":  pid,
            "team_id":    tid,
            "x":          loc_x / 10.0,  # NBA legacy = tenths of foot
            "y":          loc_y / 10.0,
            "z":          0.0,
            "source":     "data_nba_event",
            "confidence": 1.0,
        })

    written = 0
    for gid, rows in by_game.items():
        try:
            written += replace_tracking_moments_by_source(
                conn, gid, "data_nba_event", rows
            )
        except sqlite3.IntegrityError as exc:
            logger.warning("Skipping datanba game %s due to FK error: %s", gid, exc)
            conn.rollback()
    conn.commit()

    summary = {"games": len(by_game), "moments": written, "season": season}
    logger.info("datanba %s — %d games, %d moments", season, len(by_game), written)
    return summary


# ---------------------------------------------------------------------------
# Adapter: shotdetail → shot_charts (and game metadata fixer)
# ---------------------------------------------------------------------------

def ingest_shotdetail(conn: sqlite3.Connection, season: str) -> dict:
    """
    Load per-shot rows. Also fixes home/away assignment in `games` since
    shotdetail carries HTM/VTM tricodes per shot — the canonical signal.
    """
    csv_path = extracted_csv("shotdetail", season)
    if csv_path is None:
        logger.warning("No shotdetail archive for %s on disk — skipping", season)
        return {"games": 0, "shots": 0}

    # First pass: derive game metadata (HTM/VTM/date/team_ids).
    game_meta: dict[str, dict] = {}
    by_game: dict[str, list[dict]] = {}

    for row in iter_csv_rows(csv_path):
        gid = pad_game_id(row.get("GAME_ID") or "0")
        if not gid or gid == "0000000000":
            continue

        htm  = row.get("HTM") or ""
        vtm  = row.get("VTM") or ""
        date = row.get("GAME_DATE") or ""
        if date and len(date) == 8 and date.isdigit():
            date = f"{date[:4]}-{date[4:6]}-{date[6:8]}"

        tid  = _coerce_int(row.get("TEAM_ID"))
        meta = game_meta.setdefault(gid, {"htm": htm, "vtm": vtm, "date": date, "ids_by_tri": {}})
        if tid:
            tricode = htm if (row.get("TEAM_NAME") or "") and tid not in meta["ids_by_tri"].values() else None
            # Unreliable to infer tricode from TEAM_NAME alone; map shooter team to HTM/VTM by elimination later.
            meta["ids_by_tri"][tid] = (row.get("TEAM_NAME") or "")

        pid = _coerce_int(row.get("PLAYER_ID"))
        if pid:
            _ensure_player(conn, pid, row.get("PLAYER_NAME") or "")

        if tid:
            _ensure_team(conn, tid, abbreviation="", name=row.get("TEAM_NAME") or "")

        event_id = _coerce_int(row.get("GAME_EVENT_ID"))
        if event_id is None:
            continue

        by_game.setdefault(gid, []).append({
            "game_id":           gid,
            "event_id":          event_id,
            "player_id":         pid,
            "team_id":           tid,
            "period":            _coerce_int(row.get("PERIOD")) or 1,
            "minutes_remaining": _coerce_int(row.get("MINUTES_REMAINING")),
            "seconds_remaining": _coerce_int(row.get("SECONDS_REMAINING")),
            "action_type":       row.get("ACTION_TYPE") or None,
            "shot_type":         row.get("SHOT_TYPE") or None,
            "shot_zone_basic":   row.get("SHOT_ZONE_BASIC") or None,
            "shot_zone_area":    row.get("SHOT_ZONE_AREA") or None,
            "shot_zone_range":   row.get("SHOT_ZONE_RANGE") or None,
            "shot_distance":     _coerce_float(row.get("SHOT_DISTANCE")),
            "loc_x":             _coerce_float(row.get("LOC_X")),
            "loc_y":             _coerce_float(row.get("LOC_Y")),
            "made_flag":         _coerce_int(row.get("SHOT_MADE_FLAG")) or 0,
        })

    # Resolve home/away team_ids: the shooter team that matches HTM tricode is home.
    # We don't have a clean tricode→team_id map from shotdetail alone (TEAM_NAME ≠ HTM).
    # So we rely on the teams table being populated (e.g. by nbastatsv3 first).
    tri_to_id = {row["abbreviation"]: row["team_id"]
                 for row in conn.execute("SELECT team_id, abbreviation FROM teams")}
    for gid, meta in game_meta.items():
        home_id = tri_to_id.get(meta["htm"])
        away_id = tri_to_id.get(meta["vtm"])
        _ensure_game(
            conn, gid, season,
            home_team_id=home_id,
            away_team_id=away_id,
            game_date=meta["date"] or None,
        )

    # Now persist shots.
    written = 0
    for gid, rows in by_game.items():
        try:
            written += replace_shot_charts(conn, gid, rows)
        except sqlite3.IntegrityError as exc:
            logger.warning("Skipping shotdetail game %s due to FK error: %s", gid, exc)
            conn.rollback()
    conn.commit()

    summary = {"games": len(by_game), "shots": written, "season": season}
    logger.info("shotdetail %s — %d games, %d shots", season, len(by_game), written)
    return summary


# ---------------------------------------------------------------------------
# Adapter: matchups → player_matchups
# ---------------------------------------------------------------------------

def _parse_matchup_minutes(s: str) -> Optional[float]:
    """'0:34' → 0.566… (minutes as float)."""
    if not s:
        return None
    parts = s.split(":")
    try:
        if len(parts) == 2:
            return float(parts[0]) + float(parts[1]) / 60.0
        return float(s)
    except ValueError:
        return None


def ingest_matchups(conn: sqlite3.Connection, season: str) -> dict:
    csv_path = extracted_csv("matchups", season)
    if csv_path is None:
        logger.warning("No matchups archive for %s on disk — skipping", season)
        return {"games": 0, "rows": 0}

    by_game: dict[str, list[dict]] = {}
    for row in iter_csv_rows(csv_path):
        gid = pad_game_id(row.get("game_id") or "0")
        if not gid or gid == "0000000000":
            continue

        defender_id = _coerce_int(row.get("person_id"))
        offender_id = _coerce_int(row.get("matchups_person_id"))
        defender_team_id = _coerce_int(row.get("team_id"))
        if not (defender_id and offender_id and defender_team_id):
            continue

        _ensure_player(conn, defender_id,
                       f"{row.get('first_name','')} {row.get('family_name','')}",
                       position=row.get("position") or "")
        _ensure_player(conn, offender_id,
                       f"{row.get('matchups_first_name','')} {row.get('matchups_family_name','')}")
        _ensure_team(conn, defender_team_id,
                     abbreviation=row.get("team_tricode") or "",
                     name=row.get("team_name") or "")
        _ensure_team(conn, _coerce_int(row.get("home_team_id")) or 0)
        _ensure_team(conn, _coerce_int(row.get("away_team_id")) or 0)
        _ensure_game(
            conn, gid, season,
            home_team_id=_coerce_int(row.get("home_team_id")),
            away_team_id=_coerce_int(row.get("away_team_id")),
        )

        by_game.setdefault(gid, []).append({
            "game_id":             gid,
            "defender_id":         defender_id,
            "defender_team_id":    defender_team_id,
            "offender_id":         offender_id,
            "matchup_minutes":     _parse_matchup_minutes(row.get("matchup_minutes")),
            "partial_possessions": _coerce_float(row.get("partial_possessions")),
            "switches_on":         _coerce_int(row.get("switches_on")),
            "player_points":       _coerce_int(row.get("player_points")),
            "matchup_assists":     _coerce_int(row.get("matchup_assists")),
            "matchup_turnovers":   _coerce_int(row.get("matchup_turnovers")),
            "matchup_blocks":      _coerce_int(row.get("matchup_blocks")),
            "matchup_fgm":         _coerce_int(row.get("matchup_field_goals_made")),
            "matchup_fga":         _coerce_int(row.get("matchup_field_goals_attempted")),
            "matchup_fg3m":        _coerce_int(row.get("matchup_three_pointers_made")),
            "matchup_fg3a":        _coerce_int(row.get("matchup_three_pointers_attempted")),
            "matchup_ftm":         _coerce_int(row.get("matchup_free_throws_made")),
            "matchup_fta":         _coerce_int(row.get("matchup_free_throws_attempted")),
            "shooting_fouls":      _coerce_int(row.get("shooting_fouls")),
        })

    # Dedupe: matchups data sometimes has duplicate (game, defender, offender) rows
    # from box scores being broken into multiple stints. Last write wins.
    written = 0
    for gid, rows in by_game.items():
        seen: dict[tuple, dict] = {}
        for r in rows:
            seen[(r["defender_id"], r["offender_id"])] = r
        try:
            written += replace_player_matchups(conn, gid, list(seen.values()))
        except sqlite3.IntegrityError as exc:
            logger.warning("Skipping matchups game %s due to FK error: %s", gid, exc)
            conn.rollback()
    conn.commit()

    summary = {"games": len(by_game), "rows": written, "season": season}
    logger.info("matchups %s — %d games, %d matchup rows", season, len(by_game), written)
    return summary


# ---------------------------------------------------------------------------
# Orchestration / CLI
# ---------------------------------------------------------------------------

ADAPTERS = {
    "nbastatsv3": ingest_nbastatsv3,
    "pbpstats":   ingest_pbpstats,
    "datanba":    ingest_datanba,
    "shotdetail": ingest_shotdetail,
    "matchups":   ingest_matchups,
}

# Run order matters: nbastatsv3 first to populate teams + stub games,
# shotdetail next to upgrade game metadata (HTM/VTM/date),
# then sources that depend on game metadata.
RUN_ORDER = ("nbastatsv3", "shotdetail", "datanba", "pbpstats", "matchups")


def run(dataset: str, season: str) -> dict:
    init_db()
    conn = get_connection()
    try:
        if dataset == "all":
            results = {}
            for name in RUN_ORDER:
                results[name] = ADAPTERS[name](conn, season)
            return results
        if dataset not in ADAPTERS:
            raise ValueError(f"Unknown dataset {dataset!r}; choose from {sorted(ADAPTERS)} or 'all'")
        return ADAPTERS[dataset](conn, season)
    finally:
        conn.close()


def discover_seasons(datasets: tuple[str, ...] = DATASETS) -> list[str]:
    """
    Inspect data/bulk/ for archives matching one of the supported datasets and
    return the seasons present. `Path.stem` only strips the trailing `.xz`,
    so filenames like 'nbastatsv3_2024.tar.xz' need a manual `.tar` strip.
    """
    if not BULK_DIR.exists():
        return []
    years: set[int] = set()
    for p in BULK_DIR.glob("*.tar.xz"):
        name = p.name
        if name.endswith(".tar.xz"):
            name = name[: -len(".tar.xz")]
        # Skip playoff archives (suffix '_po_YYYY') for now — adapters only
        # handle regular season files. Playoff support is a separate task.
        if "_po_" in name:
            continue
        parts = name.split("_")
        if len(parts) < 2:
            continue
        dataset = parts[0]
        if dataset not in datasets:
            continue
        try:
            years.add(int(parts[-1]))
        except ValueError:
            continue
    return [year_to_season(y) for y in sorted(years)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest pre-collected NBA bulk archives")
    parser.add_argument(
        "--dataset",
        default="all",
        help=f"One of {sorted(ADAPTERS)} or 'all'",
    )
    parser.add_argument("--season", help="Season e.g. 2024-25 (omit for all on-disk seasons)")
    args = parser.parse_args()

    seasons = [args.season] if args.season else discover_seasons()
    if not seasons:
        logger.error("No archives found in %s", BULK_DIR)
        sys.exit(1)

    for s in seasons:
        logger.info("=== %s — %s ===", args.dataset, s)
        run(args.dataset, s)
