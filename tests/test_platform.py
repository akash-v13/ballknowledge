"""
tests/test_platform.py — Full test suite for the NBA analytics platform.

Tests:
  - Schema: all tables/views exist, FK integrity
  - Database: all upsert helpers, query helpers
  - Utils: parse_clock, make_lineup_key, Checkpoint
  - Ingestion logic: _build_pbp_row, _iter_moment_rows, _parse_game_meta
"""

import json
import pathlib
import sqlite3
import sys
import tempfile
import unittest

# Allow imports from project root
ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from db.database import (
    get_connection, init_db,
    upsert_team, upsert_player, upsert_game,
    insert_pbp_rows,
    upsert_lineup_stat, upsert_synergy_row, upsert_pass_row,
    upsert_player_season_stat, insert_tracking_moments,
    get_lineup_stats, get_player_synergy, get_pass_connections,
)
from ingestion.utils import parse_clock, make_lineup_key, Checkpoint
from ingestion.ingest_games import _build_pbp_row, resolve_since_date
from ingestion.ingest_sportvu import _parse_game_meta, _iter_moment_rows


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_test_db() -> tuple[pathlib.Path, sqlite3.Connection]:
    """Return a (tmp_path, conn) with schema applied."""
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    db_path = pathlib.Path(tmp.name)
    init_db(db_path)
    conn = get_connection(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    return db_path, conn


def seed_team(conn, team_id=1610612741) -> dict:
    row = {
        "team_id": team_id,
        "abbreviation": "CHI",
        "full_name": "Chicago Bulls",
        "conference": "East",
        "division": "Central",
    }
    upsert_team(conn, row)
    return row


def seed_player(conn, player_id=201565) -> dict:
    row = {
        "player_id": player_id,
        "first_name": "Derrick",
        "last_name": "Rose",
        "is_active": 1,
        "height_in": 75,
        "weight_lb": 190,
        "position": "G",
    }
    upsert_player(conn, row)
    return row


def seed_game(conn, game_id="0022300740", team_id=1610612741) -> dict:
    row = {
        "game_id": game_id,
        "season": "2023-24",
        "game_date": "2024-02-01",
        "home_team_id": team_id,
        "away_team_id": team_id,   # same team both sides for simplicity in tests
        "home_score": 110,
        "away_score": 105,
        "has_tracking": 0,
        "has_video": 0,
    }
    upsert_game(conn, row)
    return row


# ===========================================================================
# Delta-mode helpers
# ===========================================================================

class TestResolveSinceDate(unittest.TestCase):
    def setUp(self):
        self.db_path, self.conn = make_test_db()

    def tearDown(self):
        self.conn.close()
        self.db_path.unlink(missing_ok=True)

    def test_auto_falls_back_to_season_start_when_db_empty(self):
        out = resolve_since_date(self.conn, "auto", "2024-25")
        self.assertEqual(out, "2024-10-01")

    def test_auto_uses_max_game_date_when_present(self):
        seed_team(self.conn)
        upsert_game(self.conn, {
            "game_id": "0022400001", "season": "2024-25",
            "game_date": "2024-12-15",
            "home_team_id": 1610612741, "away_team_id": 1610612741,
            "home_score": 100, "away_score": 99,
            "has_tracking": 0, "has_video": 0,
        })
        upsert_game(self.conn, {
            "game_id": "0022400050", "season": "2024-25",
            "game_date": "2025-01-20",
            "home_team_id": 1610612741, "away_team_id": 1610612741,
            "home_score": 105, "away_score": 100,
            "has_tracking": 0, "has_video": 0,
        })
        self.conn.commit()
        out = resolve_since_date(self.conn, "auto", "2024-25")
        self.assertEqual(out, "2025-01-20")

    def test_explicit_date_passes_through(self):
        out = resolve_since_date(self.conn, "2024-11-15", "2024-25")
        self.assertEqual(out, "2024-11-15")

    def test_explicit_date_invalid_raises(self):
        with self.assertRaises(ValueError):
            resolve_since_date(self.conn, "not-a-date", "2024-25")

    def test_today_returns_iso_today(self):
        import datetime as _dt
        out = resolve_since_date(self.conn, "today", "2024-25")
        self.assertEqual(out, _dt.date.today().isoformat())


# ===========================================================================
# Schema tests
# ===========================================================================

class TestSchema(unittest.TestCase):

    def setUp(self):
        self.db_path, self.conn = make_test_db()

    def tearDown(self):
        self.conn.close()
        self.db_path.unlink(missing_ok=True)

    def _tables(self):
        return {
            r[0] for r in self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }

    def _views(self):
        return {
            r[0] for r in self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='view'"
            )
        }

    def test_all_tables_exist(self):
        expected = {
            "teams", "players", "rosters",
            "games", "play_by_play", "game_lineups",
            "tracking_moments", "possession_events",
            "lineup_stats", "synergy_play_types", "pass_tracking",
            "player_season_stats",
            "video_clips", "video_frames", "video_detections",
            "video_player_positions",
        }
        missing = expected - self._tables()
        self.assertFalse(missing, f"Missing tables: {missing}")

    def test_all_views_exist(self):
        expected = {
            "v_current_rosters",
            "v_player_synergy_summary",
            "v_reliable_lineups",
        }
        missing = expected - self._views()
        self.assertFalse(missing, f"Missing views: {missing}")

    def test_foreign_keys_enabled(self):
        result = self.conn.execute("PRAGMA foreign_keys").fetchone()[0]
        self.assertEqual(result, 1)

    def test_tracking_moments_columns(self):
        cols = {
            r[1] for r in self.conn.execute("PRAGMA table_info(tracking_moments)")
        }
        for expected_col in ["game_id", "event_id", "player_id", "x", "y", "z",
                              "source", "confidence", "game_clock", "shot_clock"]:
            self.assertIn(expected_col, cols)

    def test_play_by_play_columns(self):
        cols = {
            r[1] for r in self.conn.execute("PRAGMA table_info(play_by_play)")
        }
        for expected_col in ["game_id", "event_id", "clock", "clock_seconds",
                              "action_type", "qualifiers", "x_legacy", "y_legacy"]:
            self.assertIn(expected_col, cols)


# ===========================================================================
# Database upsert tests
# ===========================================================================

class TestDatabaseUpserts(unittest.TestCase):

    def setUp(self):
        self.db_path, self.conn = make_test_db()

    def tearDown(self):
        self.conn.close()
        self.db_path.unlink(missing_ok=True)

    # --- Teams ---

    def test_upsert_team_insert(self):
        seed_team(self.conn)
        self.conn.commit()
        row = self.conn.execute(
            "SELECT * FROM teams WHERE team_id = 1610612741"
        ).fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(row["abbreviation"], "CHI")

    def test_upsert_team_update(self):
        seed_team(self.conn)
        self.conn.commit()
        # Update abbreviation
        upsert_team(self.conn, {
            "team_id": 1610612741,
            "abbreviation": "CHI2",
            "full_name": "Chicago Bulls",
            "conference": "East",
            "division": "Central",
        })
        self.conn.commit()
        row = self.conn.execute(
            "SELECT abbreviation FROM teams WHERE team_id = 1610612741"
        ).fetchone()
        self.assertEqual(row["abbreviation"], "CHI2")

    # --- Players ---

    def test_upsert_player_insert(self):
        seed_player(self.conn)
        self.conn.commit()
        row = self.conn.execute(
            "SELECT * FROM players WHERE player_id = 201565"
        ).fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(row["last_name"], "Rose")
        self.assertEqual(row["position"], "G")

    def test_upsert_player_update_active_status(self):
        seed_player(self.conn)
        self.conn.commit()
        upsert_player(self.conn, {
            "player_id": 201565, "first_name": "Derrick", "last_name": "Rose",
            "is_active": 0, "height_in": 75, "weight_lb": 190, "position": "G",
        })
        self.conn.commit()
        row = self.conn.execute(
            "SELECT is_active FROM players WHERE player_id = 201565"
        ).fetchone()
        self.assertEqual(row["is_active"], 0)

    # --- Games ---

    def test_upsert_game_insert(self):
        seed_team(self.conn)
        seed_game(self.conn)
        self.conn.commit()
        row = self.conn.execute(
            "SELECT * FROM games WHERE game_id = '0022300740'"
        ).fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(row["season"], "2023-24")
        self.assertEqual(row["home_score"], 110)

    def test_upsert_game_update_score(self):
        seed_team(self.conn)
        seed_game(self.conn)
        self.conn.commit()
        # Update score
        upsert_game(self.conn, {
            "game_id": "0022300740", "season": "2023-24",
            "game_date": "2024-02-01",
            "home_team_id": 1610612741, "away_team_id": 1610612741,
            "home_score": 120, "away_score": 115,
            "has_tracking": 1, "has_video": 0,
        })
        self.conn.commit()
        row = self.conn.execute(
            "SELECT home_score, has_tracking FROM games WHERE game_id = '0022300740'"
        ).fetchone()
        self.assertEqual(row["home_score"], 120)
        self.assertEqual(row["has_tracking"], 1)

    # --- Play by play ---

    def test_insert_pbp_rows(self):
        seed_team(self.conn)
        seed_player(self.conn)
        seed_game(self.conn)
        self.conn.commit()

        rows = [
            {
                "game_id": "0022300740", "event_id": 1, "period": 1,
                "clock": "PT11M30.00S", "clock_seconds": 690.0,
                "action_type": "2pt", "sub_type": "driving layup",
                "qualifiers": '["pointsinthepaint"]',
                "player1_id": 201565, "player2_id": None,
                "team_id": 1610612741,
                "shot_result": "Made", "x_legacy": -32.0, "y_legacy": 54.0,
                "score_home": 2, "score_away": 0,
            },
            {
                "game_id": "0022300740", "event_id": 2, "period": 1,
                "clock": "PT11M00.00S", "clock_seconds": 660.0,
                "action_type": "rebound", "sub_type": "defensive",
                "qualifiers": "[]",
                "player1_id": 201565, "player2_id": None,
                "team_id": 1610612741,
                "shot_result": None, "x_legacy": None, "y_legacy": None,
                "score_home": 2, "score_away": 0,
            },
        ]
        count = insert_pbp_rows(self.conn, rows)
        self.conn.commit()
        self.assertEqual(count, 2)

    def test_insert_pbp_duplicate_ignored(self):
        seed_team(self.conn)
        seed_player(self.conn)
        seed_game(self.conn)
        self.conn.commit()

        row = {
            "game_id": "0022300740", "event_id": 1, "period": 1,
            "clock": "PT11M30.00S", "clock_seconds": 690.0,
            "action_type": "2pt", "sub_type": "layup", "qualifiers": "[]",
            "player1_id": 201565, "player2_id": None, "team_id": 1610612741,
            "shot_result": "Made", "x_legacy": None, "y_legacy": None,
            "score_home": 2, "score_away": 0,
        }
        insert_pbp_rows(self.conn, [row])
        self.conn.commit()
        # Second insert of same (game_id, event_id) should be ignored
        count = insert_pbp_rows(self.conn, [row])
        self.conn.commit()
        self.assertEqual(count, 0)

    # --- Lineup stats ---

    def test_upsert_lineup_stat(self):
        record = {
            "lineup_key": "201565-202710-2200",
            "season": "2023-24",
            "player_ids": "[201565, 202710, 2200]",
            "gp": 30, "min": 250.0,
            "off_rating": 118.5, "def_rating": 110.2,
            "net_rating": 8.3, "pace": 99.1,
            "ts_pct": 0.585, "ast_pct": 0.62, "reb_pct": 0.50, "pie": 0.54,
        }
        upsert_lineup_stat(self.conn, record)
        self.conn.commit()
        row = self.conn.execute(
            "SELECT net_rating FROM lineup_stats WHERE lineup_key = '201565-202710-2200'"
        ).fetchone()
        self.assertIsNotNone(row)
        self.assertAlmostEqual(row["net_rating"], 8.3)

    def test_upsert_lineup_stat_update(self):
        record = {
            "lineup_key": "201565-202710-2200",
            "season": "2023-24",
            "player_ids": "[201565, 202710, 2200]",
            "gp": 30, "min": 250.0,
            "off_rating": 118.5, "def_rating": 110.2,
            "net_rating": 8.3, "pace": 99.1,
            "ts_pct": 0.585, "ast_pct": 0.62, "reb_pct": 0.50, "pie": 0.54,
        }
        upsert_lineup_stat(self.conn, record)
        self.conn.commit()
        record["net_rating"] = 12.5
        record["gp"] = 40
        upsert_lineup_stat(self.conn, record)
        self.conn.commit()
        row = self.conn.execute(
            "SELECT net_rating, gp FROM lineup_stats WHERE lineup_key = '201565-202710-2200'"
        ).fetchone()
        self.assertAlmostEqual(row["net_rating"], 12.5)
        self.assertEqual(row["gp"], 40)

    # --- Synergy ---

    def test_upsert_synergy(self):
        seed_team(self.conn)
        seed_player(self.conn)
        self.conn.commit()

        record = {
            "player_id": 201565, "team_id": 1610612741,
            "season": "2023-24", "play_type": "PRBallHandler",
            "type_grouping": "offensive",
            "poss_pg": 5.2, "ppp": 1.12, "efg_pct": 0.54,
            "fg_pct": 0.48, "tov_pct": 0.09, "percentile": 78.0,
        }
        upsert_synergy_row(self.conn, record)
        self.conn.commit()
        row = self.conn.execute(
            "SELECT ppp FROM synergy_play_types WHERE player_id=201565 AND play_type='PRBallHandler'"
        ).fetchone()
        self.assertIsNotNone(row)
        self.assertAlmostEqual(row["ppp"], 1.12)

    # --- Pass tracking ---

    def test_upsert_pass_row(self):
        seed_player(self.conn)
        seed_player(self.conn, player_id=202710)
        self.conn.commit()

        record = {
            "passer_id": 201565, "receiver_id": 202710,
            "season": "2023-24", "frequency": 0.18,
            "passes_pg": 3.2, "ast_pg": 1.4, "fga_pg": 2.8, "fg_pct": 0.61,
        }
        upsert_pass_row(self.conn, record)
        self.conn.commit()
        row = self.conn.execute(
            "SELECT fg_pct FROM pass_tracking WHERE passer_id=201565 AND receiver_id=202710"
        ).fetchone()
        self.assertIsNotNone(row)
        self.assertAlmostEqual(row["fg_pct"], 0.61)

    # --- Player season stats ---

    def test_upsert_player_season_stat(self):
        seed_team(self.conn)
        seed_player(self.conn)
        self.conn.commit()

        record = {
            "player_id": 201565, "team_id": 1610612741,
            "season": "2023-24", "gp": 65,
            "pts_pg": 18.2, "reb_pg": 4.1, "ast_pg": 5.8,
            "fg_pct": 0.475, "fg3_pct": 0.32, "ts_pct": 0.55,
            "usg_pct": 0.26, "def_rating": 112.0,
        }
        upsert_player_season_stat(self.conn, record)
        self.conn.commit()
        row = self.conn.execute(
            "SELECT pts_pg, usg_pct FROM player_season_stats WHERE player_id=201565"
        ).fetchone()
        self.assertIsNotNone(row)
        self.assertAlmostEqual(row["pts_pg"], 18.2)

    # --- Tracking moments ---

    def test_insert_tracking_moments(self):
        seed_team(self.conn)
        seed_game(self.conn)
        self.conn.commit()

        rows = [
            {
                "game_id": "0022300740", "event_id": 1, "period": 1,
                "game_clock": 600.0, "shot_clock": 18.0,
                "player_id": -1, "team_id": -1,
                "x": 45.2, "y": 25.1, "z": 3.5,
                "source": "sportvu", "confidence": 1.0,
            },
            {
                "game_id": "0022300740", "event_id": 1, "period": 1,
                "game_clock": 600.0, "shot_clock": 18.0,
                "player_id": 201565, "team_id": 1610612741,
                "x": 60.0, "y": 20.0, "z": 0.0,
                "source": "sportvu", "confidence": 1.0,
            },
        ]
        count = insert_tracking_moments(self.conn, rows)
        self.conn.commit()
        self.assertEqual(count, 2)

        db_count = self.conn.execute(
            "SELECT COUNT(*) FROM tracking_moments WHERE game_id='0022300740'"
        ).fetchone()[0]
        self.assertEqual(db_count, 2)

    # --- Query helpers ---

    def test_get_lineup_stats(self):
        upsert_lineup_stat(self.conn, {
            "lineup_key": "aaa", "season": "2023-24", "player_ids": "[]",
            "gp": 10, "min": 80.0, "off_rating": 115.0, "def_rating": 108.0,
            "net_rating": 7.0, "pace": 100.0,
            "ts_pct": 0.56, "ast_pct": 0.6, "reb_pct": 0.5, "pie": 0.52,
        })
        self.conn.commit()
        rows = get_lineup_stats(self.conn, "2023-24")
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(dict(rows[0])["net_rating"], 7.0)

    def test_get_player_synergy(self):
        seed_team(self.conn)
        seed_player(self.conn)
        self.conn.commit()
        upsert_synergy_row(self.conn, {
            "player_id": 201565, "team_id": 1610612741,
            "season": "2023-24", "play_type": "Isolation",
            "type_grouping": "offensive",
            "poss_pg": 3.0, "ppp": 0.95, "efg_pct": 0.45,
            "fg_pct": 0.42, "tov_pct": 0.12, "percentile": 55.0,
        })
        self.conn.commit()
        rows = get_player_synergy(self.conn, 201565, "2023-24")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["play_type"], "Isolation")

    def test_get_pass_connections(self):
        seed_player(self.conn)
        seed_player(self.conn, player_id=202710)
        self.conn.commit()
        upsert_pass_row(self.conn, {
            "passer_id": 201565, "receiver_id": 202710,
            "season": "2023-24", "frequency": 0.2,
            "passes_pg": 3.5, "ast_pg": 1.5, "fga_pg": 3.0, "fg_pct": 0.60,
        })
        self.conn.commit()
        rows = get_pass_connections(self.conn, 201565, "2023-24")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["receiver_id"], 202710)


# ===========================================================================
# Utils tests
# ===========================================================================

class TestUtils(unittest.TestCase):

    # --- parse_clock ---

    def test_parse_clock_standard(self):
        self.assertAlmostEqual(parse_clock("PT07M14.00S"), 434.0)

    def test_parse_clock_full_quarter(self):
        self.assertAlmostEqual(parse_clock("PT12M00.00S"), 720.0)

    def test_parse_clock_seconds_only(self):
        self.assertAlmostEqual(parse_clock("PT00M30.50S"), 30.5)

    def test_parse_clock_none(self):
        self.assertIsNone(parse_clock(None))

    def test_parse_clock_empty(self):
        self.assertIsNone(parse_clock(""))

    def test_parse_clock_malformed(self):
        self.assertIsNone(parse_clock("invalid"))

    # --- make_lineup_key ---

    def test_lineup_key_sorted(self):
        key = make_lineup_key([202710, 201565, 2200])
        self.assertEqual(key, "2200-201565-202710")

    def test_lineup_key_already_sorted(self):
        key = make_lineup_key([1, 2, 3, 4, 5])
        self.assertEqual(key, "1-2-3-4-5")

    def test_lineup_key_single(self):
        key = make_lineup_key([12345])
        self.assertEqual(key, "12345")

    def test_lineup_key_deterministic(self):
        a = make_lineup_key([5, 3, 1, 4, 2])
        b = make_lineup_key([1, 2, 3, 4, 5])
        self.assertEqual(a, b)

    # --- Checkpoint ---

    def test_checkpoint_set_get(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp = Checkpoint(pathlib.Path(tmp) / "cp.json")
            cp.set("key1", "value1")
            cp.set("count", 42)
            self.assertEqual(cp.get("key1"), "value1")
            self.assertEqual(cp.get("count"), 42)
            self.assertIsNone(cp.get("missing"))
            self.assertEqual(cp.get("missing", "default"), "default")

    def test_checkpoint_persist_and_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "cp.json"
            cp1 = Checkpoint(path)
            cp1.set("done", [1, 2, 3])
            cp1.save()

            cp2 = Checkpoint(path)
            self.assertEqual(cp2.get("done"), [1, 2, 3])

    def test_checkpoint_set_converts_set_to_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "cp.json"
            cp = Checkpoint(path)
            cp.set("items", {10, 20, 30})
            cp.save()

            cp2 = Checkpoint(path)
            loaded = cp2.get("items")
            self.assertIsInstance(loaded, list)
            self.assertEqual(sorted(loaded), [10, 20, 30])

    def test_checkpoint_handles_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp = Checkpoint(pathlib.Path(tmp) / "nonexistent.json")
            self.assertIsNone(cp.get("anything"))


# ===========================================================================
# Ingestion logic tests (pure — no nba_api calls)
# ===========================================================================

class TestIngestionLogic(unittest.TestCase):

    # --- _build_pbp_row ---

    def test_build_pbp_row_standard(self):
        event = {
            "actionNumber": 47,
            "period": 1,
            "clock": "PT07M14.00S",
            "actionType": "2pt",
            "subType": "driving layup",
            "qualifiers": ["pointsinthepaint"],
            "personId": 201565,
            "assistPersonId": 202710,
            "teamId": 1610612741,
            "shotResult": "Made",
            "xLegacy": -32,
            "yLegacy": 54,
            "scoreHome": "14",
            "scoreAway": "11",
        }
        row = _build_pbp_row("0022300740", event)
        self.assertEqual(row["game_id"], "0022300740")
        self.assertEqual(row["event_id"], 47)
        self.assertEqual(row["period"], 1)
        self.assertAlmostEqual(row["clock_seconds"], 434.0)
        self.assertEqual(row["action_type"], "2pt")
        self.assertEqual(row["sub_type"], "driving layup")
        self.assertEqual(json.loads(row["qualifiers"]), ["pointsinthepaint"])
        self.assertEqual(row["player1_id"], 201565)
        self.assertEqual(row["player2_id"], 202710)
        self.assertEqual(row["shot_result"], "Made")
        self.assertAlmostEqual(row["x_legacy"], -32.0)
        self.assertAlmostEqual(row["y_legacy"], 54.0)
        self.assertEqual(row["score_home"], 14)
        self.assertEqual(row["score_away"], 11)

    def test_build_pbp_row_missing_optional_fields(self):
        event = {
            "actionNumber": 1,
            "period": 1,
            "clock": "PT12M00.00S",
            "actionType": "rebound",
        }
        row = _build_pbp_row("0022300740", event)
        self.assertEqual(row["event_id"], 1)
        self.assertIsNone(row["player1_id"])
        self.assertIsNone(row["player2_id"])
        self.assertIsNone(row["shot_result"])
        self.assertIsNone(row["x_legacy"])
        self.assertEqual(row["qualifiers"], "[]")

    def test_build_pbp_row_none_event_id_survives(self):
        event = {"actionNumber": None, "period": 1, "clock": "PT12M00.00S"}
        row = _build_pbp_row("gid", event)
        self.assertIsNone(row["event_id"])

    # --- _parse_game_meta ---

    def test_parse_game_meta_standard(self):
        raw = {"gameid": "0021500431", "gamedate": "12/23/2015", "events": []}
        meta = _parse_game_meta(raw)
        self.assertEqual(meta["game_id"], "0021500431")
        self.assertEqual(meta["game_date"], "12/23/2015")

    def test_parse_game_meta_missing_fields(self):
        meta = _parse_game_meta({})
        self.assertEqual(meta["game_id"], "")
        self.assertEqual(meta["game_date"], "")

    # --- _iter_moment_rows ---

    def _make_sportvu_event(self, event_id=1) -> dict:
        """Minimal valid SportVU event structure."""
        return {
            "eventId": str(event_id),
            "moments": [
                [
                    1,           # period
                    7200000,     # game_clock_ms
                    720.0,       # game_clock (seconds)
                    24.0,        # shot_clock
                    None,        # unused
                    [
                        [-1, -1, 45.2, 25.1, 3.5],   # ball
                        [1610612741, 201565, 60.0, 20.0, 0.0],  # player
                        [1610612741, 202710, 55.0, 30.0, 0.0],  # player
                    ],
                ],
                [
                    1, 7193000, 719.3, 23.3, None,
                    [
                        [-1, -1, 46.0, 25.5, 3.2],
                        [1610612741, 201565, 61.0, 21.0, 0.0],
                    ],
                ],
            ],
        }

    def test_iter_moment_rows_count(self):
        event = self._make_sportvu_event(event_id=5)
        rows = list(_iter_moment_rows("gid123", event))
        # moment 1 has 3 entries, moment 2 has 2 entries
        self.assertEqual(len(rows), 5)

    def test_iter_moment_rows_ball_entry(self):
        event = self._make_sportvu_event()
        rows = list(_iter_moment_rows("gid123", event))
        ball_rows = [r for r in rows if r["player_id"] == -1]
        self.assertEqual(len(ball_rows), 2)
        self.assertAlmostEqual(ball_rows[0]["x"], 45.2)
        self.assertAlmostEqual(ball_rows[0]["z"], 3.5)

    def test_iter_moment_rows_player_entry(self):
        event = self._make_sportvu_event()
        rows = list(_iter_moment_rows("gid123", event))
        player_rows = [r for r in rows if r["player_id"] == 201565]
        self.assertEqual(len(player_rows), 2)
        self.assertAlmostEqual(player_rows[0]["x"], 60.0)
        self.assertEqual(player_rows[0]["z"], 0.0)

    def test_iter_moment_rows_metadata(self):
        event = self._make_sportvu_event(event_id=7)
        rows = list(_iter_moment_rows("game_abc", event))
        self.assertTrue(all(r["game_id"] == "game_abc" for r in rows))
        self.assertTrue(all(r["event_id"] == 7 for r in rows))
        self.assertTrue(all(r["source"] == "sportvu" for r in rows))
        self.assertTrue(all(r["confidence"] == 1.0 for r in rows))
        self.assertTrue(all(r["period"] == 1 for r in rows))

    def test_iter_moment_rows_game_clock(self):
        event = self._make_sportvu_event()
        rows = list(_iter_moment_rows("gid", event))
        first_moment_rows = [r for r in rows if r["game_clock"] == 720.0]
        self.assertEqual(len(first_moment_rows), 3)

    def test_iter_moment_rows_skips_malformed(self):
        event = {
            "eventId": "1",
            "moments": [
                [1, 7200000, 720.0, 24.0, None, []],   # empty player list
                [1, 7190000, 719.0, 23.0, None, None], # None player list
                [],                                      # too short
            ],
        }
        rows = list(_iter_moment_rows("gid", event))
        self.assertEqual(len(rows), 0)

    def test_iter_moment_rows_shot_clock_none(self):
        event = {
            "eventId": "1",
            "moments": [
                [1, 7200000, 720.0, None, None, [[-1, -1, 45.0, 25.0, 3.0]]],
            ],
        }
        rows = list(_iter_moment_rows("gid", event))
        self.assertEqual(len(rows), 1)
        self.assertIsNone(rows[0]["shot_clock"])


# ===========================================================================
# View tests
# ===========================================================================

class TestViews(unittest.TestCase):

    def setUp(self):
        self.db_path, self.conn = make_test_db()

    def tearDown(self):
        self.conn.close()
        self.db_path.unlink(missing_ok=True)

    def test_v_reliable_lineups_filters_by_min(self):
        # Insert two lineups: one with enough minutes, one without
        upsert_lineup_stat(self.conn, {
            "lineup_key": "low-min", "season": "2023-24", "player_ids": "[]",
            "gp": 5, "min": 10.0, "off_rating": 110.0, "def_rating": 108.0,
            "net_rating": 2.0, "pace": 100.0,
            "ts_pct": 0.55, "ast_pct": 0.6, "reb_pct": 0.5, "pie": 0.52,
        })
        upsert_lineup_stat(self.conn, {
            "lineup_key": "high-min", "season": "2023-24", "player_ids": "[]",
            "gp": 20, "min": 150.0, "off_rating": 118.0, "def_rating": 108.0,
            "net_rating": 10.0, "pace": 100.0,
            "ts_pct": 0.58, "ast_pct": 0.62, "reb_pct": 0.51, "pie": 0.55,
        })
        self.conn.commit()

        rows = self.conn.execute("SELECT lineup_key FROM v_reliable_lineups").fetchall()
        keys = [r[0] for r in rows]
        self.assertIn("high-min", keys)
        self.assertNotIn("low-min", keys)

    def test_v_player_synergy_summary_pivot(self):
        seed_team(self.conn)
        seed_player(self.conn)
        self.conn.commit()

        for play_type, ppp in [("PRBallHandler", 1.15), ("Isolation", 0.90), ("Spotup", 1.05)]:
            upsert_synergy_row(self.conn, {
                "player_id": 201565, "team_id": 1610612741,
                "season": "2023-24", "play_type": play_type,
                "type_grouping": "offensive",
                "poss_pg": 4.0, "ppp": ppp, "efg_pct": 0.50,
                "fg_pct": 0.45, "tov_pct": 0.10, "percentile": 70.0,
            })
        self.conn.commit()

        row = self.conn.execute(
            "SELECT pnr_ball_handler_ppp, isolation_ppp, spotup_ppp "
            "FROM v_player_synergy_summary WHERE player_id = 201565"
        ).fetchone()
        self.assertIsNotNone(row)
        self.assertAlmostEqual(row["pnr_ball_handler_ppp"], 1.15)
        self.assertAlmostEqual(row["isolation_ppp"], 0.90)
        self.assertAlmostEqual(row["spotup_ppp"], 1.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
