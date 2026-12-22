"""tests/test_api.py — FastAPI endpoint tests against a seeded fixture DB.

Uses the FastAPI TestClient. Patches `get_connection` across every module
that imported it so the live DB is never touched.
"""

import asyncio
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import db.database as dbm
import ml.features as fm
import ml.play_recommender as pm
import api.deps as deps_mod
from db.database import (
    init_db, get_connection,
    upsert_team, upsert_player, upsert_game, upsert_synergy_row, upsert_player_season_stat,
    replace_possession_events, replace_shot_charts, replace_player_matchups,
)
from ingestion.utils import make_lineup_key

import httpx
from fastapi.testclient import TestClient
from api.main import app


# ---------------------------------------------------------------------------
# Fixture data
# ---------------------------------------------------------------------------

HOME, AWAY = 1610612737, 1610612738
GAME_ID = "0022400001"
SEASON = "2024-25"

# 10 player IDs — 5 per side
PLAYERS = {
    1001: ("LeBron", "James",     "F"),
    1002: ("Steph",  "Curry",     "G"),
    1003: ("Nikola", "Jokic",     "C"),
    1004: ("Luka",   "Doncic",    "G"),
    1005: ("Jayson", "Tatum",     "F"),
    2001: ("Joel",   "Embiid",    "C"),
    2002: ("Kyrie",  "Irving",    "G"),
    2003: ("Devin",  "Booker",    "G"),
    2004: ("Kevin",  "Durant",    "F"),
    2005: ("Anthony","Davis",     "F"),
}
HOME_FIVE = [1001, 1002, 1003, 1004, 1005]
AWAY_FIVE = [2001, 2002, 2003, 2004, 2005]


def seed(conn):
    upsert_team(conn, {"team_id": HOME, "abbreviation": "ATL",
                       "full_name": "Atlanta Hawks", "conference": None, "division": None})
    upsert_team(conn, {"team_id": AWAY, "abbreviation": "BOS",
                       "full_name": "Boston Celtics", "conference": None, "division": None})
    for pid, (first, last, pos) in PLAYERS.items():
        upsert_player(conn, {
            "player_id": pid, "first_name": first, "last_name": last,
            "is_active": 1, "height_in": None, "weight_lb": None, "position": pos,
        })
    upsert_game(conn, {
        "game_id": GAME_ID, "season": SEASON, "game_date": "2024-11-12",
        "home_team_id": HOME, "away_team_id": AWAY,
        "home_score": 110, "away_score": 105,
        "has_tracking": 0, "has_video": 0,
    })
    # Two possessions for /games/{id}/possessions to return
    replace_possession_events(conn, GAME_ID, [
        {"game_id": GAME_ID, "offense_team_id": HOME, "defense_team_id": AWAY,
         "period": 1, "start_clock_s": 720.0, "end_clock_s": 700.0,
         "offense_lineup_key": make_lineup_key(HOME_FIVE),
         "defense_lineup_key": make_lineup_key(AWAY_FIVE),
         "play_type": None, "play_type_source": "pbpstats",
         "outcome": "made_2", "points": 2, "terminal_event_id": None,
         "start_type": "Off Steal", "video_url": "https://x/1.mp4"},
        {"game_id": GAME_ID, "offense_team_id": AWAY, "defense_team_id": HOME,
         "period": 4, "start_clock_s": 30.0, "end_clock_s": 20.0,
         "offense_lineup_key": make_lineup_key(AWAY_FIVE),
         "defense_lineup_key": make_lineup_key(HOME_FIVE),
         "play_type": None, "play_type_source": "pbpstats",
         "outcome": "turnover", "points": 0, "terminal_event_id": None,
         "start_type": "Off Timeout", "video_url": "https://x/2.mp4"},
    ])
    # Two shots
    replace_shot_charts(conn, GAME_ID, [
        {"game_id": GAME_ID, "event_id": 7, "player_id": 1001, "team_id": HOME,
         "period": 1, "minutes_remaining": 11, "seconds_remaining": 43,
         "action_type": "Jump Shot", "shot_type": "3PT Field Goal",
         "shot_zone_basic": "Above the Break 3", "shot_zone_area": "Center(C)",
         "shot_zone_range": "24+ ft.", "shot_distance": 26.0,
         "loc_x": 0.0, "loc_y": 260.0, "made_flag": 1},
        {"game_id": GAME_ID, "event_id": 9, "player_id": 1002, "team_id": HOME,
         "period": 1, "minutes_remaining": 11, "seconds_remaining": 13,
         "action_type": "Pull-Up Jump Shot", "shot_type": "2PT Field Goal",
         "shot_zone_basic": "Mid-Range", "shot_zone_area": "Right Side(R)",
         "shot_zone_range": "16-24 ft.", "shot_distance": 21.0,
         "loc_x": 40.0, "loc_y": 200.0, "made_flag": 0},
    ])
    # One matchup row
    replace_player_matchups(conn, GAME_ID, [{
        "game_id": GAME_ID,
        "defender_id": 2001, "defender_team_id": AWAY, "offender_id": 1001,
        "matchup_minutes": 5.5, "partial_possessions": 18.2, "switches_on": 3,
        "player_points": 8, "matchup_assists": 1, "matchup_turnovers": 0,
        "matchup_blocks": 1, "matchup_fgm": 3, "matchup_fga": 7,
        "matchup_fg3m": 1, "matchup_fg3a": 3,
        "matchup_ftm": 1, "matchup_fta": 2, "shooting_fouls": 1,
    }])
    # Synergy + season stats so the recommender returns non-zero PPP for HOME
    play_types = ["PRBallHandler", "PRRollMan", "Isolation", "Transition",
                  "Postup", "Spotup", "Handoff", "Cut", "OffScreen", "OffRebound"]
    for i, pid in enumerate(HOME_FIVE + AWAY_FIVE):
        for pt in play_types:
            upsert_synergy_row(conn, {
                "player_id": pid, "team_id": HOME if pid in HOME_FIVE else AWAY,
                "season": SEASON, "play_type": pt, "type_grouping": "offensive",
                "poss_pg": 5.0, "ppp": 1.0 + (i % 5) * 0.05,
                "efg_pct": 0.55, "fg_pct": 0.5, "tov_pct": 0.1,
                "percentile": 70.0,
            })
        upsert_player_season_stat(conn, {
            "player_id": pid, "team_id": HOME if pid in HOME_FIVE else AWAY,
            "season": SEASON, "gp": 70, "pts_pg": 22.0 + i, "reb_pg": 7.0,
            "ast_pg": 5.0, "fg_pct": 0.48, "fg3_pct": 0.38, "ts_pct": 0.58,
            "usg_pct": 26.0, "def_rating": 110.0,
        })
    conn.commit()


# ---------------------------------------------------------------------------
# Test base — patches get_connection across every importing module
# ---------------------------------------------------------------------------

class ApiTestBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        cls.db_path = pathlib.Path(tmp.name)
        init_db(cls.db_path)
        cls.conn = get_connection(cls.db_path)
        cls.conn.execute("PRAGMA foreign_keys = ON")
        seed(cls.conn)

        real = dbm.get_connection
        def patched(_db_path=None):
            return real(cls.db_path)

        cls._patches = [
            patch.object(dbm,      "get_connection", patched),
            patch.object(fm,       "get_connection", patched),
            patch.object(pm,       "get_connection", patched),
            patch.object(deps_mod, "get_connection", patched),
        ]
        for p in cls._patches:
            p.start()

        # Reset cached recommenders/feature stores so they pick up the patched conn.
        deps_mod._feature_stores.clear()
        deps_mod._recommenders.clear()
        deps_mod._lineup_model = None

        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        for p in cls._patches:
            p.stop()
        cls.conn.close()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestHealth(ApiTestBase):
    def test_health(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"status": "ok"})


class TestSimultaneousRequests(ApiTestBase):
    def test_requests_at_the_same_time_all_succeed(self):
        """The page asks for seasons and plays together. FastAPI can open a request's
        connection on one thread and use it on another, which SQLite refuses by default."""
        async def ask_together():
            server = httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test")
            async with server:
                return await asyncio.gather(*(server.get(url) for url in ["/seasons", "/teams"] * 20))

        self.assertEqual({r.status_code for r in asyncio.run(ask_together())}, {200})


class TestReference(ApiTestBase):
    def test_seasons_newest_first(self):
        """The page starts on the first one."""
        self.assertEqual(self.client.get("/seasons").json(), [SEASON])
        row = {
            "player_id": 1001, "team_id": HOME, "season": "2025-26",
            "play_type": "Cut", "type_grouping": "offensive", "poss_pg": 5.0,
            "ppp": 1.0, "efg_pct": 0.5, "fg_pct": 0.5, "tov_pct": 0.1, "percentile": 50.0,
        }
        upsert_synergy_row(self.conn, row)
        self.conn.commit()
        try:
            self.assertEqual(self.client.get("/seasons").json(), ["2025-26", SEASON])
        finally:
            self.conn.execute("DELETE FROM synergy_play_types WHERE season = '2025-26'")
            self.conn.commit()

    def test_list_teams(self):
        r = self.client.get("/teams")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        # init_db seeds all 30 NBA teams; the fixture teams (ATL, BOS) are
        # among them, not the entire set.
        self.assertEqual(len(body), 30)
        abbrevs = {t["abbreviation"] for t in body}
        self.assertIn("ATL", abbrevs)
        self.assertIn("BOS", abbrevs)

    def test_search_players(self):
        r = self.client.get("/players?search=Curry")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(len(body), 1)
        self.assertEqual(body[0]["full_name"], "Steph Curry")

    def test_get_player_404(self):
        r = self.client.get("/players/9999999")
        self.assertEqual(r.status_code, 404)

    def test_player_synergy(self):
        r = self.client.get(f"/players/1001/synergy?season={SEASON}")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(len(body), 10)
        self.assertTrue(all("ppp" in row for row in body))


class TestData(ApiTestBase):
    def test_game_possessions(self):
        r = self.client.get(f"/games/{GAME_ID}/possessions")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(len(body), 2)
        starts = {p["start_type"] for p in body}
        self.assertEqual(starts, {"Off Steal", "Off Timeout"})

    def test_game_possessions_period_filter(self):
        r = self.client.get(f"/games/{GAME_ID}/possessions?period=4")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(r.json()), 1)

    def test_game_possessions_404(self):
        r = self.client.get("/games/0099999999/possessions")
        self.assertEqual(r.status_code, 404)

    def test_game_shots(self):
        r = self.client.get(f"/games/{GAME_ID}/shots")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(len(body), 2)
        made = [s for s in body if s["made"]]
        self.assertEqual(len(made), 1)

    def test_game_shots_player_filter(self):
        r = self.client.get(f"/games/{GAME_ID}/shots?player_id=1002")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(r.json()), 1)

    def test_player_matchups(self):
        r = self.client.get("/players/2001/matchups?role=defender")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(len(body), 1)
        self.assertEqual(body[0]["offender_id"], 1001)


class TestPossessionsSearch(ApiTestBase):
    def _post(self, body):
        return self.client.post("/possessions/search", json=body)

    def test_no_filters_returns_both(self):
        r = self._post({})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["total"], 2)
        self.assertEqual(len(body["results"]), 2)
        self.assertEqual(body["limit"], 50)
        self.assertEqual(body["offset"], 0)

    def test_filter_by_start_type(self):
        r = self._post({"start_type": "Off Steal"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["total"], 1)
        self.assertEqual(body["results"][0]["start_type"], "Off Steal")

    def test_filter_by_outcome(self):
        r = self._post({"outcome": "turnover"})
        self.assertEqual(r.json()["total"], 1)
        self.assertEqual(self._post({"outcome": "missed"}).json()["total"], 0)

    def test_filter_by_points_range(self):
        # Possession with 2 points + possession with 0 points
        self.assertEqual(self._post({"min_points": 1}).json()["total"], 1)
        self.assertEqual(self._post({"max_points": 0}).json()["total"], 1)
        self.assertEqual(self._post({"min_points": 2, "max_points": 2}).json()["total"], 1)

    def test_filter_by_team(self):
        r = self._post({"offense_team_id": HOME})
        self.assertEqual(r.json()["total"], 1)
        self.assertEqual(r.json()["results"][0]["offense_team_id"], HOME)

    def test_filter_by_season(self):
        # Both seeded possessions are in 2024-25
        self.assertEqual(self._post({"season": SEASON}).json()["total"], 2)
        self.assertEqual(self._post({"season": "1999-00"}).json()["total"], 0)

    def test_pagination(self):
        r = self._post({"limit": 1, "offset": 0})
        self.assertEqual(r.json()["total"], 2)
        self.assertEqual(len(r.json()["results"]), 1)
        r2 = self._post({"limit": 1, "offset": 1})
        self.assertEqual(len(r2.json()["results"]), 1)
        self.assertNotEqual(
            r.json()["results"][0]["possession_id"],
            r2.json()["results"][0]["possession_id"],
        )

    def test_has_video_filter(self):
        # Both seeded possessions have video URLs
        self.assertEqual(self._post({"has_video": True}).json()["total"], 2)
        self.assertEqual(self._post({"has_video": False}).json()["total"], 0)

    def test_combined_filters(self):
        r = self._post({"start_type": "Off Steal", "min_points": 2, "season": SEASON})
        self.assertEqual(r.json()["total"], 1)


class TestPrediction(ApiTestBase):
    def test_lineup_predict_503_without_model(self):
        r = self.client.post("/lineup/predict", json={
            "player_ids": HOME_FIVE, "season": SEASON,
        })
        self.assertEqual(r.status_code, 503)

    def test_matchup_predict_503_without_model(self):
        r = self.client.post("/matchup/predict", json={
            "offense_ids": HOME_FIVE, "defense_ids": AWAY_FIVE, "season": SEASON,
        })
        self.assertEqual(r.status_code, 503)

    def test_lineup_predict_validation_error(self):
        # Only 4 players — should fail validation.
        r = self.client.post("/lineup/predict", json={
            "player_ids": HOME_FIVE[:4], "season": SEASON,
        })
        self.assertEqual(r.status_code, 422)


class TestRecommend(ApiTestBase):
    def test_synergy_recommend(self):
        r = self.client.post("/plays/recommend", json={
            "offense_ids": HOME_FIVE, "top_n": 3,
            "method": "synergy", "season": SEASON,
        })
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["method"], "synergy")
        self.assertEqual(len(body["recommendations"]), 3)
        first = body["recommendations"][0]
        self.assertEqual(first["rank"], 1)
        self.assertEqual(len(first["player_roles"]), 5)
        wb = first["whiteboard_instructions"]
        self.assertEqual(len(wb["players"]), 5)
        self.assertIn("ball_start", wb)

    def test_recommend_validation_error(self):
        r = self.client.post("/plays/recommend", json={
            "offense_ids": HOME_FIVE[:3], "season": SEASON,
        })
        self.assertEqual(r.status_code, 422)


if __name__ == "__main__":
    unittest.main()
