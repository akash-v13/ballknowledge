"""
ingestion/load_plays.py — Load play definitions from plays/**/*.yaml into the DB.

Each YAML file is the canonical source for one play; the `plays` table is a
queryable mirror with frames/role_actions/shooters JSON-encoded.

Run:
    python -m ingestion.load_plays                     # loads every plays/**/*.yaml
    python -m ingestion.load_plays --path plays/atl    # one team's directory
    python -m ingestion.load_plays --strict            # fail fast on validation errors
"""

import argparse
import json
import logging
import pathlib
import sqlite3
import sys

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from db.database import get_connection, init_db, upsert_play
from ml.features import SYNERGY_PLAY_TYPES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

PLAYS_DIR = pathlib.Path(__file__).parent.parent / "plays"

# Required top-level YAML keys
REQUIRED_KEYS = ("id", "name", "family", "team", "season", "roles", "shooters", "frames")
VALID_FAMILIES = ("BOB", "SLOB", "HC", "ATO", "EOG", "PRESS")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _on_court(x, y) -> bool:
    """True for a spot on the 94 x 50 ft court, allowing a few feet of overhang
    because inbounders stand just out of bounds."""
    numbers = isinstance(x, (int, float)) and isinstance(y, (int, float))
    return numbers and -6 <= x <= 100 and -6 <= y <= 56


def validate_play(play: dict, source: pathlib.Path) -> list[str]:
    """Return a list of validation error messages; empty list = valid."""
    errors: list[str] = []

    for key in REQUIRED_KEYS:
        if key not in play:
            errors.append(f"missing required key: {key}")

    if errors:
        return errors

    if play.get("family") not in VALID_FAMILIES:
        errors.append(
            f"family={play['family']!r} not in {VALID_FAMILIES}"
        )

    roles = play.get("roles") or {}
    role_keys = sorted(int(k) for k in roles.keys()) if roles else []
    if role_keys != [1, 2, 3, 4, 5]:
        errors.append(f"roles must have keys 1..5, got {sorted(roles.keys())}")

    for r, info in roles.items():
        if not isinstance(info, dict):
            errors.append(f"role {r}: must be a dict, got {type(info).__name__}")
            continue
        action = info.get("primary_action")
        if action not in SYNERGY_PLAY_TYPES:
            errors.append(
                f"role {r}: primary_action={action!r} not in Synergy taxonomy"
            )

    shooters = play.get("shooters") or []
    if not isinstance(shooters, list) or not shooters:
        errors.append("shooters must be a non-empty list")
    else:
        for s in shooters:
            if s not in (1, 2, 3, 4, 5):
                errors.append(f"shooter {s} not in 1..5")

    frames = play.get("frames") or []
    if not isinstance(frames, list) or not frames:
        errors.append("frames must be a non-empty list")
    else:
        for i, frame in enumerate(frames):
            players = frame.get("players") or []
            roles_in_frame = sorted(int(p["role"]) for p in players if "role" in p)
            if roles_in_frame != [1, 2, 3, 4, 5]:
                errors.append(
                    f"frame {i + 1}: must place all 5 roles, got {roles_in_frame}"
                )
            spots = [(p.get("x"), p.get("y")) for p in players]
            spots += [(a["to_x"], a.get("to_y")) for a in frame.get("actions") or [] if "to_x" in a]
            for x, y in spots:
                if not _on_court(x, y):
                    errors.append(f"frame {i + 1}: ({x}, {y}) is off the court")

    return errors


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _to_db_row(play: dict) -> dict:
    """Pack a parsed YAML play into the `plays` table column shape."""
    # Normalise role keys to strings for stable JSON output.
    role_actions = {str(k): v for k, v in (play.get("roles") or {}).items()}
    return {
        "play_id":      play["id"],
        "name":         play["name"],
        "family":       play["family"],
        "team":         play["team"],
        "season":       play["season"],
        "source_page":  play.get("source_page"),
        "description":  (play.get("description") or "").strip() or None,
        "role_actions": json.dumps(role_actions),
        "shooters":     json.dumps(list(play["shooters"])),
        "frames":       json.dumps(play["frames"]),
    }


def load_yaml_file(path: pathlib.Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_directory(
    conn: sqlite3.Connection,
    root: pathlib.Path,
    strict: bool = False,
    prune: bool = False,
) -> dict:
    """
    Load every plays/**/*.yaml under `root` into the DB. Returns a summary dict
    with counts and a list of files that failed validation.

    `prune` also removes plays that no longer have a file, so a play that was
    renamed or dropped does not live on in the app. Only right for a load of the
    whole library, and skipped if any file failed, because a broken file is not
    a deleted play.
    """
    if not root.exists():
        logger.warning("Plays directory %s does not exist — skipping", root)
        return {"loaded": 0, "skipped": [], "errors": []}

    loaded = 0
    skipped: list[str] = []
    error_log: list[dict] = []
    seen_ids: dict[str, pathlib.Path] = {}   # play_id -> first file that wrote it

    for path in sorted(root.rglob("*.yaml")):
        if path.name.startswith("_"):
            # Meta files (e.g. _taxonomy.yaml) live alongside plays but are
            # not plays themselves. Skip without warning.
            continue
        try:
            play = load_yaml_file(path)
        except yaml.YAMLError as exc:
            msg = f"{path}: YAML parse error: {exc}"
            if strict:
                raise
            logger.warning(msg)
            error_log.append({"file": str(path), "errors": [str(exc)]})
            skipped.append(str(path))
            continue

        errors = validate_play(play, path)
        if errors:
            msg = f"{path}: {len(errors)} validation error(s):\n  - " + "\n  - ".join(errors)
            if strict:
                raise ValueError(msg)
            logger.warning(msg)
            error_log.append({"file": str(path), "errors": errors})
            skipped.append(str(path))
            continue

        play_id = play["id"]
        if play_id in seen_ids:
            # Duplicate id — INSERT OR REPLACE would silently overwrite the
            # earlier load. Surface it instead so the user can clean up.
            msg = (
                f"{path}: duplicate play_id={play_id!r} — already loaded from "
                f"{seen_ids[play_id]}. Using the later file's content (fix by "
                f"deleting one)."
            )
            if strict:
                raise ValueError(msg)
            logger.warning(msg)
            error_log.append({"file": str(path), "errors": [f"duplicate id; first seen at {seen_ids[play_id]}"]})

        seen_ids[play_id] = path
        upsert_play(conn, _to_db_row(play))
        loaded += 1

    removed = 0
    if prune and loaded and not error_log:
        gone = [(i,) for (i,) in conn.execute("SELECT play_id FROM plays") if i not in seen_ids]
        conn.executemany("DELETE FROM plays WHERE play_id = ?", gone)
        removed = len(gone)
    conn.commit()

    summary = {"loaded": loaded, "removed": removed, "skipped": skipped, "errors": error_log}
    logger.info(
        "Plays loaded: %d (removed %d without a file, skipped %d, errors %d)",
        loaded, removed, len(skipped), len(error_log),
    )
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load YAML play definitions into the DB")
    parser.add_argument(
        "--path", default=str(PLAYS_DIR),
        help=f"Directory to scan (default: {PLAYS_DIR})",
    )
    parser.add_argument(
        "--strict", action="store_true",
        help="Raise on the first validation error instead of skipping the file",
    )
    args = parser.parse_args()

    init_db()
    conn = get_connection()
    try:
        root = pathlib.Path(args.path).resolve()
        load_directory(conn, root, strict=args.strict, prune=root == PLAYS_DIR.resolve())
    finally:
        conn.close()
