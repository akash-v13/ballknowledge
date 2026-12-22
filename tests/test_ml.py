"""
tests/test_ml.py — Full test suite for the ML layer.

All tests are self-contained: they seed a temporary SQLite database with
synthetic data so no real nba_api calls are needed.

Test groups:
  TestFeatureAssembly   — FeatureStore: player/lineup vectors, training data
  TestLineupModel       — LineupModel: train, predict, save/load, feature importance
  TestPlayRecommender   — PlayRecommender: synergy mode, role assignment, whiteboard
  TestEdgeCases         — Unknown players, empty tables, malformed keys
"""

import json
import pathlib
import sqlite3
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from db.database import (
    init_db, get_connection,
    upsert_team, upsert_player, upsert_lineup_stat, upsert_synergy_row,
    upsert_player_season_stat,
)
from ml.features import FeatureStore, PLAYER_FEATURE_COLS, SYNERGY_PLAY_TYPES, AGGS
from ml.lineup_model import LineupModel
from ml.play_recommender import PlayRecommender, PLAY_TYPE_META


# ===========================================================================
# Shared seed helpers
# ===========================================================================

TEAM_ID  = 1610612741
SEASON   = "2023-24"

PLAYERS = [
    (201565, "Derrick",    "Rose",            "G"),
    (202710, "Jimmy",      "Butler",          "G"),
    (2200,   "Pau",        "Gasol",           "C"),
    (1009007,"Nikola",     "Mirotic",         "F"),
    (202734, "E'Twaun",    "Moore",           "G"),
    (203084, "Reggie",     "Jackson",         "G"),
    (203112, "Marcus",     "Morris",          "F"),
    (203083, "Andre",      "Drummond",        "C"),
    (202699, "Tobias",     "Harris",          "F"),
    (203484, "Kentavious", "Caldwell-Pope",   "G"),
    # Extra players for variety
    (2544,   "LeBron",     "James",           "F"),
    (201142, "Kevin",      "Durant",          "F"),
]

LINEUP_A = [201565, 202710, 2200, 1009007, 202734]
LINEUP_B = [203084, 203112, 203083, 202699, 203484]


def make_test_db() -> tuple[pathlib.Path, sqlite3.Connection]:
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    db_path = pathlib.Path(tmp.name)
    init_db(db_path)
    conn = get_connection(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    return db_path, conn


def seed_full_dataset(conn, season: str = SEASON, rng_seed: int = 42) -> None:
    """Seed teams, players, season stats, synergy, and lineups for one season.
    Pass different `season` + `rng_seed` to layer on additional seasons in the
    same DB for multi-season tests.
    """
    # Team
    upsert_team(conn, {
        "team_id": TEAM_ID, "abbreviation": "CHI",
        "full_name": "Chicago Bulls", "conference": "East", "division": "Central",
    })

    # Players
    for pid, first, last, pos in PLAYERS:
        upsert_player(conn, {
            "player_id": pid, "first_name": first, "last_name": last,
            "is_active": 1, "height_in": 76, "weight_lb": 215, "position": pos,
        })

    # Season stats — vary PPP per play type per player
    import random
    rng = random.Random(rng_seed)
    for pid, *_ in PLAYERS:
        upsert_player_season_stat(conn, {
            "player_id": pid, "team_id": TEAM_ID, "season": season,
            "gp": rng.randint(50, 82),
            "pts_pg":  round(rng.uniform(8, 28), 1),
            "reb_pg":  round(rng.uniform(2, 10), 1),
            "ast_pg":  round(rng.uniform(1, 9), 1),
            "fg_pct":  round(rng.uniform(0.40, 0.58), 3),
            "fg3_pct": round(rng.uniform(0.28, 0.42), 3),
            "ts_pct":  round(rng.uniform(0.50, 0.63), 3),
            "usg_pct": round(rng.uniform(0.15, 0.33), 3),
            "def_rating": round(rng.uniform(105, 118), 1),
        })

    # Synergy — all play types for all players
    for pid, *_ in PLAYERS:
        for pt in SYNERGY_PLAY_TYPES:
            upsert_synergy_row(conn, {
                "player_id": pid, "team_id": TEAM_ID, "season": season,
                "play_type": pt, "type_grouping": "offensive",
                "poss_pg":  round(rng.uniform(0.5, 8), 1),
                "ppp":      round(rng.uniform(0.7, 1.3), 3),
                "efg_pct":  round(rng.uniform(0.40, 0.60), 3),
                "fg_pct":   round(rng.uniform(0.38, 0.56), 3),
                "tov_pct":  round(rng.uniform(0.05, 0.18), 3),
                "percentile": round(rng.uniform(30, 95), 1),
            })

    # Lineups — generate enough for ML training (need > 10 with min_minutes)
    import itertools
    all_pids = [p[0] for p in PLAYERS]
    combos = list(itertools.combinations(all_pids, 5))
    import random as _r
    _r.seed(rng_seed + 99)
    chosen = _r.sample(combos, min(50, len(combos)))
    for combo in chosen:
        key = "-".join(str(p) for p in sorted(combo))
        upsert_lineup_stat(conn, {
            "lineup_key": key,
            "season":     season,
            "player_ids": json.dumps(list(combo)),
            "gp":         rng.randint(5, 40),
            "min":        round(rng.uniform(25, 300), 1),
            "off_rating": round(rng.uniform(105, 125), 1),
            "def_rating": round(rng.uniform(104, 120), 1),
            "net_rating": round(rng.uniform(-10, 18), 1),
            "pace":       round(rng.uniform(96, 104), 1),
            "ts_pct":     round(rng.uniform(0.52, 0.62), 3),
            "ast_pct":    round(rng.uniform(0.55, 0.70), 3),
            "reb_pct":    round(rng.uniform(0.46, 0.56), 3),
            "pie":        round(rng.uniform(0.48, 0.58), 3),
        })

    conn.commit()


# ===========================================================================
# Feature assembly tests
# ===========================================================================

class TestFeatureAssembly(unittest.TestCase):

    def setUp(self):
        self.db_path, self.conn = make_test_db()
        seed_full_dataset(self.conn)
        self.fs = FeatureStore(season=SEASON, db_path=self.db_path)

    def tearDown(self):
        self.conn.close()
        self.db_path.unlink(missing_ok=True)

    def test_player_feature_shape(self):
        vec = self.fs.player_features(201565)
        self.assertEqual(vec.shape, (len(PLAYER_FEATURE_COLS),))

    def test_player_feature_no_nan(self):
        vec = self.fs.player_features(201565)
        self.assertFalse(np.isnan(vec).any(), "Player feature vector contains NaN")

    def test_player_feature_unknown_returns_zeros(self):
        vec = self.fs.player_features(player_id=9999999)
        self.assertTrue((vec == 0).all())

    def test_lineup_feature_shape(self):
        vec = self.fs.lineup_features(LINEUP_A)
        expected_dim = len(PLAYER_FEATURE_COLS) * len(AGGS)
        self.assertEqual(vec.shape, (expected_dim,))

    def test_lineup_feature_no_nan(self):
        vec = self.fs.lineup_features(LINEUP_A)
        self.assertFalse(np.isnan(vec).any(), "Lineup feature vector contains NaN")

    def test_lineup_feature_wrong_size_raises(self):
        with self.assertRaises(ValueError):
            self.fs.lineup_features([201565, 202710, 2200])    # only 3 players

    def test_feature_dim_property(self):
        self.assertEqual(self.fs.feature_dim, len(PLAYER_FEATURE_COLS) * len(AGGS))

    def test_model_input_dim_property(self):
        self.assertEqual(self.fs.model_input_dim, self.fs.feature_dim * 2)

    def test_lineup_feature_names_length(self):
        names = self.fs.lineup_feature_names()
        self.assertEqual(len(names), self.fs.feature_dim)

    def test_model_feature_names_length(self):
        names = self.fs.model_feature_names()
        self.assertEqual(len(names), self.fs.model_input_dim)

    def test_model_feature_names_prefixes(self):
        names = self.fs.model_feature_names()
        off_names = [n for n in names if n.startswith("off_")]
        def_names = [n for n in names if n.startswith("def_")]
        self.assertEqual(len(off_names), self.fs.feature_dim)
        self.assertEqual(len(def_names), self.fs.feature_dim)

    def test_build_training_data_shape(self):
        X, y, meta = self.fs.build_training_data()
        self.assertEqual(X.shape[1], self.fs.feature_dim)
        self.assertEqual(len(X), len(y))
        self.assertEqual(len(X), len(meta))

    def test_build_training_data_no_nan(self):
        X, y, _ = self.fs.build_training_data()
        self.assertFalse(np.isnan(X).any(), "Training X contains NaN")
        self.assertFalse(np.isnan(y).any(), "Training y contains NaN")

    def test_build_training_data_y_range(self):
        _, y, _ = self.fs.build_training_data()
        # Synthetic net ratings are in [-10, 18]
        self.assertTrue((y >= -20).all())
        self.assertTrue((y <= 25).all())

    def test_build_training_data_meta_columns(self):
        _, _, meta = self.fs.build_training_data()
        for col in ["lineup_key", "season", "gp", "min"]:
            self.assertIn(col, meta.columns)

    def test_different_lineups_have_different_vectors(self):
        vec_a = self.fs.lineup_features(LINEUP_A)
        vec_b = self.fs.lineup_features(LINEUP_B)
        self.assertFalse(np.array_equal(vec_a, vec_b))

    def test_cache_is_reused(self):
        """Calling player_features twice should reuse the cached per-season df."""
        self.fs.player_features(201565)
        df_ref = id(self.fs._player_dfs[self.fs.season])
        self.fs.player_features(202710)
        self.assertEqual(id(self.fs._player_dfs[self.fs.season]), df_ref)


# ===========================================================================
# Lineup model tests
# ===========================================================================

class TestLineupModel(unittest.TestCase):

    def setUp(self):
        self.db_path, self.conn = make_test_db()
        seed_full_dataset(self.conn)
        self.model = LineupModel(
            season=SEASON,
            db_path=self.db_path,
            n_iter=3,     # fast for tests
            cv_folds=3,
            random_state=42,
        )

    def tearDown(self):
        self.conn.close()
        self.db_path.unlink(missing_ok=True)

    def test_train_returns_meta(self):
        meta = self.model.train()
        for key in ["mae_cv", "r2_cv", "mae_full", "r2_full",
                    "n_samples", "n_features", "best_params"]:
            self.assertIn(key, meta, f"Missing key: {key}")

    def test_train_metrics_are_finite(self):
        meta = self.model.train()
        import math
        self.assertTrue(math.isfinite(meta["mae_cv"]))
        self.assertTrue(math.isfinite(meta["r2_cv"]))
        self.assertGreater(meta["n_samples"], 0)

    def test_predict_lineup_returns_float(self):
        self.model.train()
        result = self.model.predict_lineup(LINEUP_A)
        self.assertIsInstance(result, float)

    def test_predict_lineup_in_plausible_range(self):
        self.model.train()
        result = self.model.predict_lineup(LINEUP_A)
        # Net rating should be in a plausible range
        self.assertGreater(result, -50)
        self.assertLess(result, 50)

    def test_predict_matchup_returns_float(self):
        self.model.train()
        result = self.model.predict_matchup(LINEUP_A, LINEUP_B)
        self.assertIsInstance(result, float)

    def test_predict_before_train_raises(self):
        with self.assertRaises(RuntimeError):
            self.model.predict_lineup(LINEUP_A)

    def test_feature_importance_shape(self):
        self.model.train()
        df = self.model.feature_importance(top_n=10)
        self.assertEqual(len(df), 10)
        self.assertIn("feature", df.columns)
        self.assertIn("importance", df.columns)

    def test_feature_importance_sorted(self):
        self.model.train()
        df = self.model.feature_importance(top_n=20)
        importances = df["importance"].tolist()
        self.assertEqual(importances, sorted(importances, reverse=True))

    def test_feature_importance_no_negatives(self):
        self.model.train()
        df = self.model.feature_importance()
        self.assertTrue((df["importance"] >= 0).all())

    def test_save_and_load(self):
        self.model.train()
        pred_before = self.model.predict_lineup(LINEUP_A)

        with tempfile.TemporaryDirectory() as tmp:
            model_dir = pathlib.Path(tmp)
            self.model.save(model_dir)

            # Verify files exist
            self.assertTrue((model_dir / "lineup_model.pkl").exists())
            self.assertTrue((model_dir / "lineup_model_meta.json").exists())

            # Load and check predictions match
            loaded = LineupModel.load(model_dir, db_path=self.db_path)
            pred_after = loaded.predict_lineup(LINEUP_A)

        self.assertAlmostEqual(pred_before, pred_after, places=5)

    def test_load_missing_file_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                LineupModel.load(pathlib.Path(tmp))

    def test_train_meta_season_matches(self):
        meta = self.model.train()
        self.assertEqual(meta["season"], SEASON)

    def test_n_features_matches_feature_store(self):
        meta = self.model.train()
        expected = FeatureStore(season=SEASON, db_path=self.db_path).feature_dim
        self.assertEqual(meta["n_features"], expected)


# ===========================================================================
# Play recommender tests
# ===========================================================================

class TestPlayRecommender(unittest.TestCase):

    def setUp(self):
        self.db_path, self.conn = make_test_db()
        seed_full_dataset(self.conn)
        self.rec = PlayRecommender(season=SEASON, db_path=self.db_path)

    def tearDown(self):
        self.conn.close()
        self.db_path.unlink(missing_ok=True)

    def test_recommend_returns_list(self):
        recs = self.rec.recommend(LINEUP_A, top_n=3)
        self.assertIsInstance(recs, list)
        self.assertEqual(len(recs), 3)

    def test_recommend_rank_ordering(self):
        recs = self.rec.recommend(LINEUP_A, top_n=5)
        ranks = [r.rank for r in recs]
        self.assertEqual(ranks, [1, 2, 3, 4, 5])

    def test_recommend_ppp_descending(self):
        recs = self.rec.recommend(LINEUP_A, top_n=5)
        ppps = [r.predicted_ppp for r in recs]
        self.assertEqual(ppps, sorted(ppps, reverse=True))

    def test_recommend_has_required_fields(self):
        recs = self.rec.recommend(LINEUP_A, top_n=1)
        rec = recs[0]
        self.assertIsNotNone(rec.play_type)
        self.assertIsNotNone(rec.display_name)
        self.assertIsNotNone(rec.diagram_key)
        self.assertIsNotNone(rec.explanation)
        self.assertGreater(len(rec.player_roles), 0)

    def test_recommend_method_is_synergy(self):
        recs = self.rec.recommend(LINEUP_A, top_n=3, method="synergy")
        self.assertTrue(all(r.method == "synergy" for r in recs))

    def test_recommend_wrong_lineup_size_raises(self):
        with self.assertRaises(ValueError):
            self.rec.recommend([201565, 202710], top_n=3)

    def test_player_roles_assigned(self):
        recs = self.rec.recommend(LINEUP_A, top_n=1)
        roles = {r.role for r in recs[0].player_roles}
        self.assertIn("primary", roles)

    def test_player_roles_count(self):
        recs = self.rec.recommend(LINEUP_A, top_n=1)
        self.assertEqual(len(recs[0].player_roles), 5)

    def test_player_roles_have_actions(self):
        recs = self.rec.recommend(LINEUP_A, top_n=1)
        for pr in recs[0].player_roles:
            self.assertIsInstance(pr.action, str)
            self.assertGreater(len(pr.action), 0)

    def test_whiteboard_has_required_keys(self):
        recs = self.rec.recommend(LINEUP_A, top_n=1)
        wb = recs[0].whiteboard_instructions
        for key in ["play_type", "diagram_key", "players", "ball_start"]:
            self.assertIn(key, wb, f"Missing whiteboard key: {key}")

    def test_whiteboard_players_count(self):
        recs = self.rec.recommend(LINEUP_A, top_n=1)
        wb = recs[0].whiteboard_instructions
        self.assertEqual(len(wb["players"]), 5)

    def test_whiteboard_players_never_share_a_spot(self):
        """Play types with no secondary player have four spacers to place."""
        for rec in self.rec.recommend(LINEUP_A, top_n=11):
            spots = [(p["court_x"], p["court_y"]) for p in rec.whiteboard_instructions["players"]]
            self.assertEqual(len(set(spots)), 5, rec.play_type)

    def test_whiteboard_players_have_court_coords(self):
        recs = self.rec.recommend(LINEUP_A, top_n=1)
        for player in recs[0].whiteboard_instructions["players"]:
            self.assertIn("court_x", player)
            self.assertIn("court_y", player)
            self.assertGreater(player["court_x"], 0)
            self.assertGreater(player["court_y"], 0)

    def test_whiteboard_coords_in_court_bounds(self):
        """Court is 94 × 50 feet — all positions should be inside."""
        recs = self.rec.recommend(LINEUP_A, top_n=5)
        for rec in recs:
            for player in rec.whiteboard_instructions.get("players", []):
                self.assertGreaterEqual(player["court_x"], 0)
                self.assertLessEqual(player["court_x"], 94)
                self.assertGreaterEqual(player["court_y"], 0)
                self.assertLessEqual(player["court_y"], 50)

    def test_explanation_is_non_empty_string(self):
        recs = self.rec.recommend(LINEUP_A, top_n=3)
        for rec in recs:
            self.assertIsInstance(rec.explanation, str)
            self.assertGreater(len(rec.explanation), 0)

    def test_explanation_mentions_player(self):
        recs = self.rec.recommend(LINEUP_A, top_n=1)
        # Top recommendation explanation should name the primary player
        primary = next(p for p in recs[0].player_roles if p.role == "primary")
        last_name = primary.name.split()[-1]
        self.assertIn(last_name, recs[0].explanation)

    def test_recommendation_to_dict_serialisable(self):
        recs = self.rec.recommend(LINEUP_A, top_n=1)
        d = self.rec.recommendation_to_dict(recs[0])
        # Must be JSON-serialisable
        json_str = json.dumps(d)
        self.assertGreater(len(json_str), 0)

    def test_different_lineups_get_different_recommendations(self):
        recs_a = self.rec.recommend(LINEUP_A, top_n=1)
        recs_b = self.rec.recommend(LINEUP_B, top_n=1)
        # Different lineups should not always produce identical top PPP
        # (with synthetic random data this holds with very high probability)
        ppps_a = recs_a[0].predicted_ppp
        ppps_b = recs_b[0].predicted_ppp
        # Not strictly required to differ but primary players should differ
        primary_a = next(p.name for p in recs_a[0].player_roles if p.role == "primary")
        primary_b = next(p.name for p in recs_b[0].player_roles if p.role == "primary")
        # At least one attribute should differ
        self.assertTrue(
            ppps_a != ppps_b or primary_a != primary_b,
            "Two completely different lineups produced identical recommendations",
        )

    def test_fallback_to_synergy_when_model_not_trained(self):
        """Requesting model mode without training falls back to synergy."""
        recs = self.rec.recommend(LINEUP_A, top_n=3, method="model")
        self.assertTrue(all(r.method == "synergy" for r in recs))

    def test_top_n_respected(self):
        for n in [1, 3, 5, 10]:
            recs = self.rec.recommend(LINEUP_A, top_n=n)
            self.assertLessEqual(len(recs), n)

    def test_play_type_in_known_set(self):
        recs = self.rec.recommend(LINEUP_A, top_n=10)
        known = set(PLAY_TYPE_META.keys())
        for rec in recs:
            self.assertIn(rec.play_type, known)

    def test_diagram_key_is_string(self):
        recs = self.rec.recommend(LINEUP_A, top_n=3)
        for rec in recs:
            self.assertIsInstance(rec.diagram_key, str)
            self.assertGreater(len(rec.diagram_key), 0)

    def test_confidence_in_range(self):
        recs = self.rec.recommend(LINEUP_A, top_n=10)
        for rec in recs:
            self.assertGreaterEqual(rec.confidence, 0.0)
            self.assertLessEqual(rec.confidence, 1.0)


# ===========================================================================
# Edge case tests
# ===========================================================================

class TestEdgeCases(unittest.TestCase):

    def setUp(self):
        self.db_path, self.conn = make_test_db()

    def tearDown(self):
        self.conn.close()
        self.db_path.unlink(missing_ok=True)

    def test_feature_store_empty_db_raises(self):
        """FeatureStore should raise a clear error on empty DB."""
        fs = FeatureStore(season=SEASON, db_path=self.db_path)
        with self.assertRaises(RuntimeError):
            fs.build_training_data()

    def test_lineup_model_insufficient_data_raises(self):
        """LineupModel.train should raise if too few samples."""
        # Seed only 5 lineups (below the 10 minimum)
        upsert_team(self.conn, {
            "team_id": TEAM_ID, "abbreviation": "CHI",
            "full_name": "Chicago Bulls", "conference": "East", "division": "Central",
        })
        for pid, first, last, pos in PLAYERS[:5]:
            upsert_player(self.conn, {
                "player_id": pid, "first_name": first, "last_name": last,
                "is_active": 1, "height_in": 76, "weight_lb": 215, "position": pos,
            })
            upsert_player_season_stat(self.conn, {
                "player_id": pid, "team_id": TEAM_ID, "season": SEASON,
                "gp": 60, "pts_pg": 15.0, "reb_pg": 5.0, "ast_pg": 3.0,
                "fg_pct": 0.47, "fg3_pct": 0.35, "ts_pct": 0.55,
                "usg_pct": 0.22, "def_rating": 112.0,
            })
        # Only 3 lineups — below threshold
        for i in range(3):
            combo = [PLAYERS[i][0], PLAYERS[(i+1)%5][0], PLAYERS[(i+2)%5][0],
                     PLAYERS[(i+3)%5][0], PLAYERS[(i+4)%5][0]]
            key = "-".join(str(p) for p in sorted(combo))
            upsert_lineup_stat(self.conn, {
                "lineup_key": key, "season": SEASON,
                "player_ids": json.dumps(combo),
                "gp": 5, "min": 30.0,
                "off_rating": 110.0, "def_rating": 108.0, "net_rating": 2.0,
                "pace": 100.0, "ts_pct": 0.55, "ast_pct": 0.6,
                "reb_pct": 0.5, "pie": 0.52,
            })
        self.conn.commit()

        model = LineupModel(season=SEASON, db_path=self.db_path, n_iter=2, cv_folds=2)
        with self.assertRaises(RuntimeError):
            model.train()

    def test_unknown_player_in_lineup_uses_zeros(self):
        """Lineup with an unknown player should use zero vector, not crash."""
        seed_full_dataset(self.conn)
        fs = FeatureStore(season=SEASON, db_path=self.db_path)
        # Mix known and unknown player
        lineup_with_unknown = [201565, 202710, 2200, 1009007, 9999999]
        vec = fs.lineup_features(lineup_with_unknown)
        self.assertEqual(vec.shape, (fs.feature_dim,))
        self.assertFalse(np.isnan(vec).any())

    def test_play_recommender_lineup_size_validation(self):
        seed_full_dataset(self.conn)
        rec = PlayRecommender(season=SEASON, db_path=self.db_path)
        with self.assertRaises(ValueError):
            rec.recommend([201565])   # too few

    def test_play_recommender_all_unknown_players(self):
        """Recommender with all unknown players should return zeros-based recs."""
        seed_full_dataset(self.conn)
        rec = PlayRecommender(season=SEASON, db_path=self.db_path)
        unknown_lineup = [9000001, 9000002, 9000003, 9000004, 9000005]
        recs = rec.recommend(unknown_lineup, top_n=3)
        # Should return recommendations (based on zero vectors), not crash
        self.assertEqual(len(recs), 3)
        for r in recs:
            self.assertEqual(len(r.player_roles), 5)


# ===========================================================================
# Multi-season FeatureStore + LineupModel
# ===========================================================================

SEASONS_MULTI = ["2022-23", "2023-24", "2024-25"]


class TestMultiSeasonFeatureStore(unittest.TestCase):
    def setUp(self):
        self.db_path, self.conn = make_test_db()
        for i, s in enumerate(SEASONS_MULTI):
            seed_full_dataset(self.conn, season=s, rng_seed=42 + i)
        self.fs = FeatureStore(seasons=SEASONS_MULTI, db_path=self.db_path)

    def tearDown(self):
        self.conn.close()
        self.db_path.unlink(missing_ok=True)

    def test_inference_default_is_most_recent(self):
        # season is the last one in the list — used for predict_lineup default.
        self.assertEqual(self.fs.season, SEASONS_MULTI[-1])

    def test_per_season_player_dfs_cached_independently(self):
        self.fs.player_features(201565, season=SEASONS_MULTI[0])
        self.fs.player_features(201565, season=SEASONS_MULTI[1])
        self.assertIn(SEASONS_MULTI[0], self.fs._player_dfs)
        self.assertIn(SEASONS_MULTI[1], self.fs._player_dfs)
        # Different seasons → different ppp values, so different vectors.
        v0 = self.fs.player_features(201565, season=SEASONS_MULTI[0])
        v1 = self.fs.player_features(201565, season=SEASONS_MULTI[1])
        self.assertFalse(np.array_equal(v0, v1))

    def test_pooled_training_data_includes_every_season(self):
        X, y, meta = self.fs.build_training_data()
        seasons_seen = set(meta["season"].unique())
        self.assertEqual(seasons_seen, set(SEASONS_MULTI))
        # Each season should contribute roughly the same number of lineups
        # (the seed produces 50 combos × min-filter, ~25 each survive).
        counts = meta["season"].value_counts()
        self.assertGreaterEqual(counts.min(), 5)

    def test_lineup_features_uses_specified_season(self):
        v0 = self.fs.lineup_features(LINEUP_A, season=SEASONS_MULTI[0])
        v1 = self.fs.lineup_features(LINEUP_A, season=SEASONS_MULTI[-1])
        self.assertFalse(np.array_equal(v0, v1))

    def test_back_compat_season_kwarg_still_works(self):
        fs = FeatureStore(season=SEASONS_MULTI[1], db_path=self.db_path)
        self.assertEqual(fs.seasons, [SEASONS_MULTI[1]])
        self.assertEqual(fs.season, SEASONS_MULTI[1])

    def test_constructor_rejects_both_arg_forms(self):
        with self.assertRaises(ValueError):
            FeatureStore(season="2024-25", seasons=["2024-25"], db_path=self.db_path)


class TestMultiSeasonLineupModel(unittest.TestCase):
    def setUp(self):
        self.db_path, self.conn = make_test_db()
        for i, s in enumerate(SEASONS_MULTI):
            seed_full_dataset(self.conn, season=s, rng_seed=42 + i)

    def tearDown(self):
        self.conn.close()
        self.db_path.unlink(missing_ok=True)

    def test_pooled_training_meta(self):
        model = LineupModel(seasons=SEASONS_MULTI, db_path=self.db_path,
                            n_iter=2, cv_folds=3)
        meta = model.train()
        self.assertEqual(meta["seasons"], SEASONS_MULTI)
        self.assertEqual(set(meta["per_season_counts"].keys()), set(SEASONS_MULTI))
        # Pooled training set should be at least 3× the single-season size
        single = LineupModel(season=SEASONS_MULTI[0], db_path=self.db_path,
                             n_iter=2, cv_folds=3).train()
        self.assertGreater(meta["n_samples"], single["n_samples"] * 2)

    def test_save_load_round_trip_preserves_seasons(self):
        import tempfile as _tmp, pathlib as _path
        scratch = _path.Path(_tmp.mkdtemp(prefix="lm_save_"))
        model = LineupModel(seasons=SEASONS_MULTI, db_path=self.db_path,
                            n_iter=2, cv_folds=3)
        model.train()
        model.save(model_dir=scratch)

        loaded = LineupModel.load(model_dir=scratch, db_path=self.db_path)
        self.assertEqual(loaded.seasons, SEASONS_MULTI)
        self.assertEqual(loaded.season, SEASONS_MULTI[-1])

    def test_predict_uses_inference_season(self):
        model = LineupModel(seasons=SEASONS_MULTI, db_path=self.db_path,
                            n_iter=2, cv_folds=3)
        model.train()
        # Should not raise and should return a finite float.
        rating = model.predict_lineup(LINEUP_A)
        self.assertIsInstance(rating, float)
        self.assertFalse(np.isnan(rating))


if __name__ == "__main__":
    unittest.main(verbosity=2)
