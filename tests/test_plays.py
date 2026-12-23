"""tests/test_plays.py — Loader and API tests for the play library."""

import json
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


from db.database import (
    get_connection, init_db,
    upsert_play,
)
from ingestion.load_plays import (
    validate_play, load_directory,
)
from ml.play_probability import load_play_from_db


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_test_db():
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    p = pathlib.Path(tmp.name)
    init_db(p)
    conn = get_connection(p)
    conn.execute("PRAGMA foreign_keys = ON")
    return p, conn


SAMPLE_PLAY = {
    "id": "test_horns_2024_25",
    "name": "Horns - Test",
    "family": "HC",
    "team": "TST",
    "season": "2024-25",
    "source_page": 1,
    "description": "Synthetic horns set used for testing",
    "roles": {
        1: {"primary_action": "PRBallHandler", "description": "Initiator"},
        2: {"primary_action": "Spotup",        "description": "Right wing"},
        3: {"primary_action": "Spotup",        "description": "Left wing"},
        4: {"primary_action": "PRRollMan",     "description": "Right elbow screener"},
        5: {"primary_action": "PRRollMan",     "description": "Left elbow screener"},
    },
    "shooters": [1, 4, 2],
    "frames": [
        {
            "frame": 1,
            "description": "Setup",
            "players": [
                {"role": 1, "x": 47, "y": 25},
                {"role": 2, "x": 80, "y": 42},
                {"role": 3, "x": 80, "y": 8},
                {"role": 4, "x": 70, "y": 30},
                {"role": 5, "x": 70, "y": 20},
            ],
            "actions": [],
        },
    ],
}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

class TestValidatePlay(unittest.TestCase):
    def test_valid_play_passes(self):
        errors = validate_play(SAMPLE_PLAY, pathlib.Path("test"))
        self.assertEqual(errors, [], f"unexpected errors: {errors}")

    def test_missing_required_key(self):
        bad = {k: v for k, v in SAMPLE_PLAY.items() if k != "shooters"}
        errors = validate_play(bad, pathlib.Path("test"))
        self.assertTrue(any("shooters" in e for e in errors))

    def test_bad_family_rejected(self):
        bad = {**SAMPLE_PLAY, "family": "WHATEVER"}
        errors = validate_play(bad, pathlib.Path("test"))
        self.assertTrue(any("family" in e for e in errors))

    def test_invalid_synergy_action_rejected(self):
        bad = {
            **SAMPLE_PLAY,
            "roles": {
                **SAMPLE_PLAY["roles"],
                1: {"primary_action": "Floppy"},  # not in Synergy taxonomy
            },
        }
        errors = validate_play(bad, pathlib.Path("test"))
        self.assertTrue(any("primary_action" in e for e in errors))

    def test_missing_role_rejected(self):
        bad = {**SAMPLE_PLAY, "roles": dict(list(SAMPLE_PLAY["roles"].items())[:4])}
        errors = validate_play(bad, pathlib.Path("test"))
        self.assertTrue(any("roles" in e for e in errors))

    def test_frame_with_missing_player_rejected(self):
        bad_frame = {
            "frame": 1, "description": "missing player",
            "players": SAMPLE_PLAY["frames"][0]["players"][:4],
            "actions": [],
        }
        bad = {**SAMPLE_PLAY, "frames": [bad_frame]}
        errors = validate_play(bad, pathlib.Path("test"))
        self.assertTrue(any("frame" in e for e in errors))


# ---------------------------------------------------------------------------
# Real-file loader (uses the actual plays/ directory)
# ---------------------------------------------------------------------------

class TestLoadDirectory(unittest.TestCase):
    def test_loads_three_sample_plays(self):
        db_path, conn = make_test_db()
        try:
            summary = load_directory(conn, ROOT / "plays")
            self.assertGreaterEqual(summary["loaded"], 3)
            self.assertEqual(summary["errors"], [])
            ids = {r[0] for r in conn.execute("SELECT play_id FROM plays")}
            self.assertIn("atl_bob_3_weak_2018_19", ids)
            self.assertIn("atl_delay_chicago_2018_19", ids)
            self.assertIn("atl_delay_chicago_split_exit_2018_19", ids)
        finally:
            conn.close()
            db_path.unlink(missing_ok=True)

    def _load_two_then_delete_one(self, **kwargs):
        """Load two plays, delete one file, load again. Returns the ids left and the summary."""
        import tempfile

        import yaml

        db_path, conn = make_test_db()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                folder = pathlib.Path(tmp)
                for name in ("kept", "renamed"):
                    (folder / f"{name}.yaml").write_text(yaml.safe_dump({**SAMPLE_PLAY, "id": name}))
                load_directory(conn, folder)
                (folder / "renamed.yaml").unlink()
                if kwargs.pop("break_a_file", False):
                    (folder / "broken.yaml").write_text("id: broken\n")
                summary = load_directory(conn, folder, **kwargs)
            return {r[0] for r in conn.execute("SELECT play_id FROM plays")}, summary
        finally:
            conn.close()
            db_path.unlink(missing_ok=True)

    def test_a_full_load_drops_plays_whose_file_is_gone(self):
        ids, summary = self._load_two_then_delete_one(prune=True)
        self.assertEqual(ids, {"kept"})
        self.assertEqual(summary["removed"], 1)

    def test_a_partial_load_drops_nothing(self):
        ids, _ = self._load_two_then_delete_one()
        self.assertEqual(ids, {"kept", "renamed"})

    def test_nothing_is_dropped_when_a_file_is_broken(self):
        ids, _ = self._load_two_then_delete_one(prune=True, break_a_file=True)
        self.assertEqual(ids, {"kept", "renamed"})

    def test_each_loaded_play_round_trips(self):
        db_path, conn = make_test_db()
        try:
            load_directory(conn, ROOT / "plays")
            play = load_play_from_db(conn, "atl_bob_3_weak_2018_19")
            self.assertIsNotNone(play)
            self.assertEqual(play["name"], "BOB - 3 Weak")
            self.assertIn("1", play["role_actions"])
            self.assertEqual(len(play["frames"]), 2)
        finally:
            conn.close()
            db_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

from unittest.mock import patch
import db.database as dbm
import ml.features as fm
import api.deps as deps_mod
from fastapi.testclient import TestClient
from api.main import app


def _seed_play(conn):
    upsert_play(conn, {
        **{k: SAMPLE_PLAY[k] for k in ("name", "family", "team", "season", "source_page", "description")},
        "play_id":      SAMPLE_PLAY["id"],
        "role_actions": json.dumps({str(k): v for k, v in SAMPLE_PLAY["roles"].items()}),
        "shooters":     json.dumps(SAMPLE_PLAY["shooters"]),
        "frames":       json.dumps(SAMPLE_PLAY["frames"]),
    })
    conn.commit()


class TestPlaysAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db_path, cls.conn = make_test_db()
        _seed_play(cls.conn)

        real = dbm.get_connection
        def patched(_db_path=None):
            return real(cls.db_path)

        cls._patches = [
            patch.object(dbm,      "get_connection", patched),
            patch.object(fm,       "get_connection", patched),
            patch.object(deps_mod, "get_connection", patched),
        ]
        for p in cls._patches:
            p.start()

        deps_mod._feature_stores.clear()
        deps_mod._lineup_model = None

        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        for p in cls._patches:
            p.stop()
        cls.conn.close()
        cls.db_path.unlink(missing_ok=True)

    def test_list_plays(self):
        r = self.client.get("/plays")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        ids = {p["play_id"] for p in body}
        self.assertIn(SAMPLE_PLAY["id"], ids)

    def test_list_plays_filtered_by_team(self):
        r = self.client.get(f"/plays?team={SAMPLE_PLAY['team']}")
        body = r.json()
        self.assertTrue(all(p["team"] == SAMPLE_PLAY["team"] for p in body))

    def test_get_play_detail(self):
        r = self.client.get(f"/plays/{SAMPLE_PLAY['id']}")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["name"], SAMPLE_PLAY["name"])
        self.assertEqual(len(body["frames"]), 1)
        self.assertEqual(set(body["role_actions"].keys()), {"1", "2", "3", "4", "5"})

    def test_get_play_404(self):
        r = self.client.get("/plays/does_not_exist")
        self.assertEqual(r.status_code, 404)


if __name__ == "__main__":
    unittest.main()
