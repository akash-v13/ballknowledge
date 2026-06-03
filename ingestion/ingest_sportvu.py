"""
ingestion/ingest_sportvu.py — Load SportVU JSON files into tracking_moments (L3).

Accepts either a single .json file or a directory of .json files
(after 7z extraction from the nba-movement-data repo).

Run:
    python -m ingestion.ingest_sportvu --path /data/sportvu/0021500431.json
    python -m ingestion.ingest_sportvu --path /data/sportvu/          # whole dir
"""

import argparse
import json
import logging
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from db.database import get_connection, init_db, insert_tracking_moments, upsert_game
from ingestion.utils import Checkpoint, rate_limited_call

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

CHECKPOINT_DIR = pathlib.Path(__file__).parent.parent / "checkpoints"
BALL_ID = -1
BATCH_SIZE = 5_000   # rows per DB insert batch


def _parse_game_meta(raw: dict) -> dict:
    """Extract game-level metadata from SportVU JSON root."""
    game_id   = str(raw.get("gameid", ""))
    game_date = str(raw.get("gamedate", ""))
    return {"game_id": game_id, "game_date": game_date}


def _iter_moment_rows(game_id: str, event: dict):
    """
    Generator — yields one tracking_moments row dict per player/ball
    per moment in the event.

    SportVU moment structure:
        [period, game_clock_ms, game_clock, shot_clock, null, [
            [team_id, player_id, x, y, z],  ← ball: team_id=-1, player_id=-1
            [team_id, player_id, x, y, 0],  ← players: z=0
            ...
        ]]
    """
    event_id = int(event.get("eventId", 0))

    for moment in event.get("moments", []):
        if len(moment) < 6:
            continue

        period      = moment[0]
        game_clock  = float(moment[2]) if moment[2] is not None else 0.0
        shot_clock  = float(moment[3]) if moment[3] is not None else None
        player_data = moment[5]

        if not player_data:
            continue

        for entry in player_data:
            if len(entry) < 5:
                continue

            team_id, player_id, x, y, z = (
                int(entry[0]),
                int(entry[1]),
                float(entry[2]),
                float(entry[3]),
                float(entry[4]),
            )

            yield {
                "game_id":    game_id,
                "event_id":   event_id,
                "period":     period,
                "game_clock": game_clock,
                "shot_clock": shot_clock,
                "player_id":  player_id,
                "team_id":    team_id,
                "x":          x,
                "y":          y,
                "z":          z,
                "source":     "sportvu",
                "confidence": 1.0,
            }


def ingest_file(conn, json_path: pathlib.Path) -> int:
    """
    Parse one SportVU JSON file and insert all moments.
    Returns total rows inserted.
    """
    logger.info("Loading %s …", json_path.name)

    with open(json_path) as f:
        raw = json.load(f)

    meta    = _parse_game_meta(raw)
    game_id = meta["game_id"]

    if not game_id:
        logger.warning("No game_id in %s — skipping", json_path.name)
        return 0

    # Ensure game row exists (minimal upsert — no score data from SportVU)
    game_row = {
        "game_id":      game_id,
        "season":       "2015-16",          # SportVU data is all 2015-16
        "game_date":    meta["game_date"],
        "home_team_id": 0,                  # unknown from SportVU JSON alone
        "away_team_id": 0,
        "home_score":   None,
        "away_score":   None,
        "has_tracking": 1,
        "has_video":    0,
    }
    upsert_game(conn, game_row)

    events = raw.get("events", [])
    logger.info("  %d events in %s", len(events), json_path.name)

    total  = 0
    batch: list[dict] = []

    for event in events:
        for row in _iter_moment_rows(game_id, event):
            batch.append(row)
            if len(batch) >= BATCH_SIZE:
                inserted = insert_tracking_moments(conn, batch)
                total += inserted
                batch.clear()

    # Flush remaining
    if batch:
        total += insert_tracking_moments(conn, batch)

    conn.commit()
    logger.info("  Inserted %d moment rows for game %s", total, game_id)
    return total


def run(path: pathlib.Path) -> None:
    init_db()
    cp = Checkpoint(CHECKPOINT_DIR / "sportvu_files.json")
    done: set[str] = set(cp.get("done_files", []))

    # Collect files to process
    if path.is_dir():
        files = sorted(path.glob("*.json"))
    elif path.is_file() and path.suffix == ".json":
        files = [path]
    else:
        raise ValueError(f"--path must be a .json file or directory, got: {path}")

    pending = [f for f in files if f.name not in done]
    logger.info("%d files to process (%d already done)", len(pending), len(done))

    conn = get_connection()
    conn.execute("PRAGMA foreign_keys = ON")

    try:
        for json_file in pending:
            try:
                ingest_file(conn, json_file)
            except Exception as exc:
                logger.error("Failed on %s: %s", json_file.name, exc)
                conn.rollback()
                continue

            done.add(json_file.name)
            cp.set("done_files", done)
            cp.save()

        logger.info("SportVU ingestion complete ✓")
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest SportVU tracking JSON files")
    parser.add_argument(
        "--path",
        type=pathlib.Path,
        required=True,
        help="Path to a single .json file or a directory of .json files",
    )
    args = parser.parse_args()
    run(args.path)
