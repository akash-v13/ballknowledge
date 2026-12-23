"""tests/test_plays.py — Loader, estimator, and API tests for named plays."""

import json
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


from db.database import (
    get_connection, init_db,
    upsert_team, upsert_player, upsert_synergy_row, upsert_play,
)
from ingestion.load_plays import (
    validate_play, load_directory,
)
from ml.play_probability import (
    PlayProbabilityEstimator, load_play_from_db, LEAGUE_DEFAULT_PPP,
)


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
# PlayProbabilityEstimator
# ---------------------------------------------------------------------------

TEAM = 1610612737
SEASON = "2024-25"
OFFENSE = [1001, 1002, 1003, 1004, 1005]
DEFENSE = [2001, 2002, 2003, 2004, 2005]


def _seed_estimator_fixture(conn):
    upsert_team(conn, {
        "team_id": TEAM, "abbreviation": "TST",
        "full_name": "Testers", "conference": None, "division": None,
    })
    for pid in (*OFFENSE, *DEFENSE):
        upsert_player(conn, {
            "player_id": pid,
            "first_name": f"Player{pid}", "last_name": "X",
            "is_active": 1, "height_in": None, "weight_lb": None, "position": "G",
        })
    # Give every player a 1.20 PPP for every Synergy action — easy expected math.
    PLAY_TYPES = [
        "PRBallHandler", "PRRollMan", "Isolation", "Transition",
        "Postup", "Spotup", "Handoff", "Cut", "OffScreen", "OffRebound",
    ]
    for pid in OFFENSE:
        for pt in PLAY_TYPES:
            upsert_synergy_row(conn, {
                "player_id": pid, "team_id": TEAM, "season": SEASON,
                "play_type": pt, "type_grouping": "offensive",
                "poss_pg": 5.0, "ppp": 1.20,
                "efg_pct": 0.55, "fg_pct": 0.50, "tov_pct": 0.10, "percentile": 80.0,
            })
    # Also seed the play.
    upsert_play(conn, {
        "play_id":      SAMPLE_PLAY["id"],
        "name":         SAMPLE_PLAY["name"],
        "family":       SAMPLE_PLAY["family"],
        "team":         SAMPLE_PLAY["team"],
        "season":       SAMPLE_PLAY["season"],
        "source_page":  SAMPLE_PLAY["source_page"],
        "description":  SAMPLE_PLAY["description"],
        "role_actions": json.dumps({
            str(k): v for k, v in SAMPLE_PLAY["roles"].items()
        }),
        "shooters":     json.dumps(SAMPLE_PLAY["shooters"]),
        "frames":       json.dumps(SAMPLE_PLAY["frames"]),
    })
    conn.commit()


class TestEstimator(unittest.TestCase):
    def setUp(self):
        self.db_path, self.conn = make_test_db()
        _seed_estimator_fixture(self.conn)

    def tearDown(self):
        self.conn.close()
        self.db_path.unlink(missing_ok=True)

    def test_known_inputs_known_output(self):
        play = load_play_from_db(self.conn, SAMPLE_PLAY["id"])
        est = PlayProbabilityEstimator(season=SEASON, db_path=self.db_path)
        result = est.estimate(play, OFFENSE)
        # Every player has 1.20 PPP for every action → all aggregates = 1.20.
        self.assertAlmostEqual(result.predicted_ppp,    1.20, places=2)
        self.assertAlmostEqual(result.shooters_avg_ppp, 1.20, places=2)
        self.assertAlmostEqual(result.lineup_avg_ppp,   1.20, places=2)

    def test_breakdown_marks_shooters(self):
        play = load_play_from_db(self.conn, SAMPLE_PLAY["id"])
        est = PlayProbabilityEstimator(season=SEASON, db_path=self.db_path)
        result = est.estimate(play, OFFENSE)
        marked_shooters = {r.role for r in result.role_breakdown if r.is_shooter}
        self.assertEqual(marked_shooters, set(SAMPLE_PLAY["shooters"]))

    def test_missing_synergy_falls_back_with_note(self):
        # New player with NO synergy rows.
        upsert_player(self.conn, {
            "player_id": 9999, "first_name": "No", "last_name": "Data",
            "is_active": 1, "height_in": None, "weight_lb": None, "position": "G",
        })
        self.conn.commit()
        roster = [9999] + OFFENSE[1:]
        play = load_play_from_db(self.conn, SAMPLE_PLAY["id"])
        est = PlayProbabilityEstimator(season=SEASON, db_path=self.db_path)
        result = est.estimate(play, roster)
        self.assertTrue(any("9999" in n for n in result.notes))

    def test_wrong_offense_size_raises(self):
        play = load_play_from_db(self.conn, SAMPLE_PLAY["id"])
        est = PlayProbabilityEstimator(season=SEASON, db_path=self.db_path)
        with self.assertRaises(ValueError):
            est.estimate(play, OFFENSE[:4])

    def test_default_path_when_no_synergy_no_shots(self):
        """Player with neither Synergy nor shot_charts data → 'default' source."""
        from db.database import upsert_player
        upsert_player(self.conn, {
            "player_id": 7777, "first_name": "No", "last_name": "Data",
            "is_active": 1, "height_in": None, "weight_lb": None, "position": "G",
        })
        self.conn.commit()
        roster = [7777] + OFFENSE[1:]
        play = load_play_from_db(self.conn, SAMPLE_PLAY["id"])
        est = PlayProbabilityEstimator(season=SEASON, db_path=self.db_path)
        result = est.estimate(play, roster)
        # role 1 has no synergy and no shots → default source.
        role_one = next(r for r in result.role_breakdown if r.role == 1)
        self.assertEqual(role_one.ppp_source, "default")
        self.assertEqual(role_one.ppp, LEAGUE_DEFAULT_PPP)


# ---------------------------------------------------------------------------
# Tier B (shot-zone override)
# ---------------------------------------------------------------------------

class TestShotZoneTier(unittest.TestCase):
    """
    Verifies that when a player has ≥ floor shots in zones associated with
    a shooting action, the estimator switches from Synergy to shot-zone PPP
    (or blends, for sample sizes between floor and full-trust).
    """
    def setUp(self):
        self.db_path, self.conn = make_test_db()
        _seed_estimator_fixture(self.conn)

        # Spotup-heavy play: every role has primary_action=Spotup.
        spotup_play_id = "spotup_only"
        from db.database import upsert_play
        spotup_roles = {str(r): {"primary_action": "Spotup"} for r in (1, 2, 3, 4, 5)}
        upsert_play(self.conn, {
            "play_id":      spotup_play_id,
            "name":         "Spotup Only",
            "family":       "HC",
            "team":         "TST",
            "season":       SEASON,
            "source_page":  None,
            "description":  "All five spot up",
            "role_actions": json.dumps(spotup_roles),
            "shooters":     json.dumps([1, 2, 3, 4, 5]),
            "frames":       json.dumps([{
                "frame": 1, "description": "all spot up",
                "players": [{"role": r, "x": 80, "y": 25} for r in (1, 2, 3, 4, 5)],
                "actions": [],
            }]),
        })
        self.spotup_play_id = spotup_play_id

        # Seed a game so shot_charts joins on g.season correctly.
        from db.database import upsert_game
        upsert_game(self.conn, {
            "game_id": "GTEST1", "season": SEASON,
            "game_date": "2024-11-01",
            "home_team_id": TEAM, "away_team_id": TEAM,
            "home_score": 100, "away_score": 99,
            "has_tracking": 0, "has_video": 0,
        })
        self.conn.commit()

    def tearDown(self):
        self.conn.close()
        self.db_path.unlink(missing_ok=True)

    def _seed_shots(self, player_id, n_shots, made_pct, is_three=False):
        """Quick helper: insert n_shots into shot_charts in a Spotup zone."""
        zone = "Above the Break 3" if is_three else "Mid-Range"
        shot_type = "3PT Field Goal" if is_three else "2PT Field Goal"
        n_made = int(round(n_shots * made_pct))
        rows = []
        for i in range(n_shots):
            rows.append({
                "game_id": "GTEST1", "event_id": 100 + i,
                "player_id": player_id, "team_id": TEAM, "period": 1,
                "minutes_remaining": 8, "seconds_remaining": 0,
                "action_type": "Jump Shot", "shot_type": shot_type,
                "shot_zone_basic": zone, "shot_zone_area": "Center(C)",
                "shot_zone_range": "24+ ft.", "shot_distance": 25.0,
                "loc_x": 0.0, "loc_y": 240.0,
                "made_flag": 1 if i < n_made else 0,
            })
        # We need additive inserts across multiple test calls — do them inline.
        self.conn.executemany("""
            INSERT INTO shot_charts
                (game_id, event_id, player_id, team_id, period,
                 minutes_remaining, seconds_remaining, action_type, shot_type,
                 shot_zone_basic, shot_zone_area, shot_zone_range,
                 shot_distance, loc_x, loc_y, made_flag)
            VALUES
                (:game_id, :event_id, :player_id, :team_id, :period,
                 :minutes_remaining, :seconds_remaining, :action_type, :shot_type,
                 :shot_zone_basic, :shot_zone_area, :shot_zone_range,
                 :shot_distance, :loc_x, :loc_y, :made_flag)
        """, rows)
        self.conn.commit()

    def test_synergy_source_when_no_shots(self):
        """No shot_charts data → fall back to Synergy (the seeded 1.20)."""
        play = load_play_from_db(self.conn, self.spotup_play_id)
        est = PlayProbabilityEstimator(season=SEASON, db_path=self.db_path)
        result = est.estimate(play, OFFENSE)
        for row in result.role_breakdown:
            self.assertEqual(row.ppp_source, "synergy")
            self.assertAlmostEqual(row.ppp, 1.20, places=2)

    def test_shot_zone_source_when_sample_above_full_trust(self):
        """Player with 100+ Spotup shots → uses shot-zone PPP unshrunk."""
        # 100 above-the-break 3s at 40% → 1.20 PPP exactly (40% × 3pts).
        self._seed_shots(OFFENSE[0], n_shots=100, made_pct=0.40, is_three=True)
        play = load_play_from_db(self.conn, self.spotup_play_id)
        est = PlayProbabilityEstimator(season=SEASON, db_path=self.db_path)
        result = est.estimate(play, OFFENSE)
        role_one = next(r for r in result.role_breakdown if r.role == 1)
        self.assertEqual(role_one.ppp_source, "shot_zone")
        self.assertEqual(role_one.sample_size, 100)
        self.assertAlmostEqual(role_one.ppp, 1.20, places=2)

    def test_blended_source_at_intermediate_sample(self):
        """50 shots is between floor (30) and full trust (100) → blend."""
        # 50 mid-range at 50% → 1.00 PPP. Synergy seeded at 1.20.
        self._seed_shots(OFFENSE[1], n_shots=50, made_pct=0.50, is_three=False)
        play = load_play_from_db(self.conn, self.spotup_play_id)
        est = PlayProbabilityEstimator(season=SEASON, db_path=self.db_path)
        result = est.estimate(play, OFFENSE)
        role_two = next(r for r in result.role_breakdown if r.role == 2)
        self.assertEqual(role_two.ppp_source, "blended")
        self.assertEqual(role_two.sample_size, 50)
        # Weight toward shot_zone = (50-30)/(100-30) ≈ 0.286
        # Blended = 0.286 × 1.00 + 0.714 × 1.20 ≈ 1.143
        self.assertAlmostEqual(role_two.ppp, 1.143, places=2)

    def test_below_floor_falls_back_to_synergy(self):
        """20 shots is below the floor (30) → synergy wins."""
        self._seed_shots(OFFENSE[2], n_shots=20, made_pct=0.50, is_three=True)
        play = load_play_from_db(self.conn, self.spotup_play_id)
        est = PlayProbabilityEstimator(season=SEASON, db_path=self.db_path)
        result = est.estimate(play, OFFENSE)
        role_three = next(r for r in result.role_breakdown if r.role == 3)
        self.assertEqual(role_three.ppp_source, "synergy")
        self.assertAlmostEqual(role_three.ppp, 1.20, places=2)

    def test_no_zone_mapping_actions_always_use_synergy(self):
        """PRBallHandler / Isolation / Transition don't have shot zones."""
        from db.database import upsert_play
        play_id = "iso_only"
        roles = {str(r): {"primary_action": "Isolation"} for r in (1, 2, 3, 4, 5)}
        upsert_play(self.conn, {
            "play_id":      play_id,
            "name":         "Iso Only",
            "family":       "HC",
            "team":         "TST",
            "season":       SEASON,
            "source_page":  None,
            "description":  None,
            "role_actions": json.dumps(roles),
            "shooters":     json.dumps([1, 2, 3, 4, 5]),
            "frames":       json.dumps([{
                "frame": 1, "description": "iso", "actions": [],
                "players": [{"role": r, "x": 75, "y": 25} for r in (1, 2, 3, 4, 5)],
            }]),
        })
        # Seed 200 made jumpshots — should still use synergy (no zone mapping).
        self._seed_shots(OFFENSE[0], n_shots=200, made_pct=0.50, is_three=True)
        self.conn.commit()
        play = load_play_from_db(self.conn, play_id)
        est = PlayProbabilityEstimator(season=SEASON, db_path=self.db_path)
        result = est.estimate(play, OFFENSE)
        for row in result.role_breakdown:
            self.assertEqual(row.ppp_source, "synergy")


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

from unittest.mock import patch
import db.database as dbm
import ml.features as fm
import ml.play_recommender as pm
import ml.play_probability as ppm
import api.deps as deps_mod
from fastapi.testclient import TestClient
from api.main import app


class TestPlaysAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db_path, cls.conn = make_test_db()
        _seed_estimator_fixture(cls.conn)

        real = dbm.get_connection
        def patched(_db_path=None):
            return real(cls.db_path)

        cls._patches = [
            patch.object(dbm,      "get_connection", patched),
            patch.object(fm,       "get_connection", patched),
            patch.object(pm,       "get_connection", patched),
            patch.object(ppm,      "get_connection", patched),
            patch.object(deps_mod, "get_connection", patched),
        ]
        for p in cls._patches:
            p.start()

        deps_mod._feature_stores.clear()
        deps_mod._recommenders.clear()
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

    def test_play_probability_returns_breakdown(self):
        r = self.client.post(
            f"/plays/{SAMPLE_PLAY['id']}/probability",
            json={"offense_ids": OFFENSE, "season": SEASON},
        )
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(len(body["role_breakdown"]), 5)
        self.assertAlmostEqual(body["predicted_ppp"], 1.20, places=2)
        # Without defense_ids, defender fields are None.
        self.assertTrue(all(r["defender_id"] is None for r in body["role_breakdown"]))

    def test_play_probability_with_defense_carries_defender_info(self):
        r = self.client.post(
            f"/plays/{SAMPLE_PLAY['id']}/probability",
            json={"offense_ids": OFFENSE, "defense_ids": DEFENSE, "season": SEASON},
        )
        self.assertEqual(r.status_code, 200)
        body = r.json()
        # Each role gets a defender_id and a defender_name (resolved from players).
        for row in body["role_breakdown"]:
            self.assertIsNotNone(row["defender_id"])
            self.assertIsNotNone(row["defender_name"])
        # Roles map to defense_ids by index.
        for i, row in enumerate(body["role_breakdown"]):
            self.assertEqual(row["defender_id"], DEFENSE[i])

    def test_play_probability_with_wrong_defense_size_422(self):
        r = self.client.post(
            f"/plays/{SAMPLE_PLAY['id']}/probability",
            json={"offense_ids": OFFENSE, "defense_ids": DEFENSE[:4], "season": SEASON},
        )
        self.assertEqual(r.status_code, 422)

    def test_play_probability_validation_error(self):
        r = self.client.post(
            f"/plays/{SAMPLE_PLAY['id']}/probability",
            json={"offense_ids": OFFENSE[:4], "season": SEASON},
        )
        self.assertEqual(r.status_code, 422)


if __name__ == "__main__":
    unittest.main()
