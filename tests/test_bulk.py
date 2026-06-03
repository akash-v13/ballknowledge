"""
tests/test_bulk.py — Tests for ingestion.ingest_bulk.

Each adapter is tested against a synthetic .tar.xz archive built on the fly
in a tempdir. No real downloads.

Coverage:
  - Season/year/game_id helpers
  - Archive extraction + caching
  - All five adapters: nbastatsv3, pbpstats, datanba, shotdetail, matchups
  - Idempotency (re-ingesting replaces, doesn't duplicate)
  - Schema migration (re-running init_db is safe)
"""

import io
import pathlib
import sqlite3
import sys
import tarfile
import tempfile
import unittest

ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from db.database import (
    get_connection, init_db, _apply_column_migrations,
    upsert_team, upsert_player, upsert_game,
)
import ingestion.ingest_bulk as bulk
from ingestion.ingest_bulk import (
    season_to_year, year_to_season, pad_game_id,
    extracted_csv,
    ingest_nbastatsv3, ingest_pbpstats,
    ingest_datanba, ingest_shotdetail, ingest_matchups,
)


HOME = 1610612737   # Atlanta Hawks
AWAY = 1610612738   # Boston Celtics


# ---------------------------------------------------------------------------
# Test fixture builders
# ---------------------------------------------------------------------------

def _write_archive(bulk_dir: pathlib.Path, dataset: str, season: str, csv_text: str) -> pathlib.Path:
    year = season_to_year(season)
    archive = bulk_dir / f"{dataset}_{year}.tar.xz"
    csv_name = f"{dataset}_{year}.csv"

    data = csv_text.encode("utf-8")
    info = tarfile.TarInfo(name=csv_name)
    info.size = len(data)
    with tarfile.open(archive, mode="w:xz") as tar:
        tar.addfile(info, io.BytesIO(data))
    return archive


def _temp_bulk_setup() -> tuple[pathlib.Path, pathlib.Path, sqlite3.Connection]:
    """Tempdir for archives + a fresh DB. Returns (bulk_dir, db_path, conn)."""
    work = pathlib.Path(tempfile.mkdtemp(prefix="bulk_test_"))
    bulk_dir = work / "bulk"
    bulk_dir.mkdir()
    db_path = work / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    return bulk_dir, db_path, conn


def _seed_teams(conn):
    upsert_team(conn, {"team_id": HOME, "abbreviation": "ATL",
                       "full_name": "Atlanta Hawks", "conference": None, "division": None})
    upsert_team(conn, {"team_id": AWAY, "abbreviation": "BOS",
                       "full_name": "Boston Celtics", "conference": None, "division": None})


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

class TestSeasonHelpers(unittest.TestCase):
    def test_season_to_year(self):
        self.assertEqual(season_to_year("2024-25"), 2024)
        self.assertEqual(season_to_year("1996-97"), 1996)

    def test_year_to_season(self):
        self.assertEqual(year_to_season(2024), "2024-25")
        self.assertEqual(year_to_season(1999), "1999-00")
        self.assertEqual(year_to_season(2009), "2009-10")

    def test_pad_game_id(self):
        self.assertEqual(pad_game_id("22400001"), "0022400001")
        self.assertEqual(pad_game_id(22400001), "0022400001")
        self.assertEqual(pad_game_id("0022400001"), "0022400001")


class TestArchiveExtraction(unittest.TestCase):
    def setUp(self):
        self.bulk_dir, _, _ = _temp_bulk_setup()
        self._orig_bulk = bulk.BULK_DIR
        bulk.BULK_DIR = self.bulk_dir

    def tearDown(self):
        bulk.BULK_DIR = self._orig_bulk

    def test_extract_and_cache(self):
        _write_archive(self.bulk_dir, "nbastatsv3", "2024-25", "header\nrow1\n")
        path1 = extracted_csv("nbastatsv3", "2024-25")
        self.assertIsNotNone(path1)
        self.assertTrue(path1.exists())
        # Second call hits the cache (same path).
        path2 = extracted_csv("nbastatsv3", "2024-25")
        self.assertEqual(path1, path2)

    def test_missing_archive_returns_none(self):
        self.assertIsNone(extracted_csv("nbastatsv3", "1999-00"))


# ---------------------------------------------------------------------------
# nbastatsv3
# ---------------------------------------------------------------------------

NBASTATSV3_CSV = """actionNumber,clock,period,teamId,teamTricode,personId,playerName,playerNameI,xLegacy,yLegacy,shotDistance,shotResult,isFieldGoal,scoreHome,scoreAway,pointsTotal,location,description,actionType,subType,videoAvailable,shotValue,actionId,gameId
1,PT12M00.00S,1,0,,0,,,0,0,0,,0,0,0,0,,Game Start,period,start,0,0,1,22400001
2,PT11M30.00S,1,1610612737,ATL,1642258,Zaccharie Risacher,Z. Risacher,-168,205,26,Made,1,3,0,3,Above,Risacher 26' 3PT,3pt,Pull-Up Jump Shot,1,3,2,22400001
3,PT11M00.00S,1,1610612738,BOS,201935,Jayson Tatum,J. Tatum,40,200,21,Missed,1,3,0,0,Above,Tatum 21' Pull-Up,2pt,Pull-Up Jump Shot,1,2,3,22400001
"""


class TestNbastatsv3Adapter(unittest.TestCase):
    def setUp(self):
        self.bulk_dir, self.db_path, self.conn = _temp_bulk_setup()
        self._orig_bulk = bulk.BULK_DIR
        bulk.BULK_DIR = self.bulk_dir
        _write_archive(self.bulk_dir, "nbastatsv3", "2024-25", NBASTATSV3_CSV)

    def tearDown(self):
        bulk.BULK_DIR = self._orig_bulk
        self.conn.close()

    def test_loads_pbp_and_stubs_metadata(self):
        result = ingest_nbastatsv3(self.conn, "2024-25")
        self.assertEqual(result["events"], 3)
        self.assertEqual(result["games"], 1)

        # init_db seeds all 30 NBA teams; HOME and AWAY are among them.
        team_ids = {r["team_id"] for r in self.conn.execute("SELECT team_id FROM teams").fetchall()}
        self.assertIn(HOME, team_ids)
        self.assertIn(AWAY, team_ids)

        players = self.conn.execute("SELECT player_id FROM players").fetchall()
        self.assertEqual({r["player_id"] for r in players}, {1642258, 201935})

        games = self.conn.execute("SELECT game_id FROM games").fetchall()
        self.assertEqual([r["game_id"] for r in games], ["0022400001"])

        pbp = self.conn.execute(
            "SELECT action_type, shot_result, x_legacy FROM play_by_play WHERE event_id = 2"
        ).fetchone()
        self.assertEqual(pbp["action_type"], "3pt")
        self.assertEqual(pbp["shot_result"], "Made")
        self.assertEqual(pbp["x_legacy"], -168.0)

    def test_idempotent(self):
        ingest_nbastatsv3(self.conn, "2024-25")
        n1 = self.conn.execute("SELECT COUNT(*) FROM play_by_play").fetchone()[0]
        ingest_nbastatsv3(self.conn, "2024-25")
        n2 = self.conn.execute("SELECT COUNT(*) FROM play_by_play").fetchone()[0]
        self.assertEqual(n1, n2)


# ---------------------------------------------------------------------------
# pbpstats
# ---------------------------------------------------------------------------

PBPSTATS_CSV = """ENDTIME,EVENTS,FG2A,FG2M,FG3A,FG3M,GAMEDATE,GAMEID,NONSHOOTINGFOULSTHATRESULTEDINFTS,OFFENSIVEREBOUNDS,OPPONENT,PERIOD,SHOOTINGFOULSDRAWN,STARTSCOREDIFFERENTIAL,STARTTIME,STARTTYPE,TURNOVERS,DESCRIPTION,URL
00:42,Wallace 14' Driving Floating Jump Shot (7 PTS),1,1,0,0,2024-11-12,22400001,0,0,BOS,4,0,-3,00:54,Off Long Mid-Range Make,0,Wallace 14' Driving,https://x/1.mp4
00:06,MISS Daniels 10' Driving Floating Jump Shot,2,1,0,0,2024-11-12,22400001,0,1,BOS,4,0,-1,00:21,Off Timeout,0,MISS Daniels,https://x/2.mp4
00:06,Okongwu Tip Layup Shot,2,1,0,0,2024-11-12,22400001,0,1,BOS,4,0,-1,00:21,Off Timeout,0,Okongwu Tip Layup,https://x/2.mp4
00:03,Daniels Bad Pass Turnover,0,0,0,0,2024-11-12,22400001,0,0,BOS,4,0,1,00:04,Off Timeout,1,Daniels Bad Pass,https://x/3.mp4
"""


class TestPbpstatsAdapter(unittest.TestCase):
    def setUp(self):
        self.bulk_dir, self.db_path, self.conn = _temp_bulk_setup()
        self._orig_bulk = bulk.BULK_DIR
        bulk.BULK_DIR = self.bulk_dir
        _write_archive(self.bulk_dir, "pbpstats", "2024-25", PBPSTATS_CSV)
        # pbpstats relies on teams + games already existing.
        _seed_teams(self.conn)
        upsert_game(self.conn, {
            "game_id": "0022400001", "season": "2024-25",
            "game_date": "2024-11-12",
            "home_team_id": HOME, "away_team_id": AWAY,
            "home_score": 100, "away_score": 99,
            "has_tracking": 0, "has_video": 0,
        })

    def tearDown(self):
        bulk.BULK_DIR = self._orig_bulk
        self.conn.close()

    def test_dedupes_multi_row_possessions(self):
        result = ingest_pbpstats(self.conn, "2024-25")
        # 4 raw rows but 2 of them share (start, end) → dedupe to 3 possessions.
        self.assertEqual(result["possessions"], 3)

    def test_outcome_classification(self):
        ingest_pbpstats(self.conn, "2024-25")
        rows = self.conn.execute(
            "SELECT outcome, points, start_type, video_url, play_type_source "
            "FROM possession_events ORDER BY start_clock_s DESC"
        ).fetchall()
        outcomes = [r["outcome"] for r in rows]
        self.assertIn("made_2", outcomes)
        self.assertIn("turnover", outcomes)
        self.assertTrue(all(r["play_type_source"] == "pbpstats" for r in rows))
        self.assertTrue(all(r["video_url"] for r in rows))

    def test_offense_team_inferred_from_opponent(self):
        ingest_pbpstats(self.conn, "2024-25")
        rows = self.conn.execute(
            "SELECT offense_team_id, defense_team_id FROM possession_events"
        ).fetchall()
        # Opponent in CSV is 'BOS' so defense should be AWAY (BOS), offense HOME (ATL).
        for r in rows:
            self.assertEqual(r["defense_team_id"], AWAY)
            self.assertEqual(r["offense_team_id"], HOME)


# ---------------------------------------------------------------------------
# datanba
# ---------------------------------------------------------------------------

DATANBA_CSV = """evt,wallclk,cl,de,locX,locY,opt1,opt2,opt3,opt4,mtype,etype,opid,tid,pid,hs,vs,epid,oftid,ord,pts,PERIOD,GAME_ID
2,2024-11-13T00:10:24.900Z,12:00,Start Period,0,-80,0,0,0,0,0,12,,0,0,0,0,,0,20000,0,1,22400001
7,2024-11-13T00:11:00.000Z,11:43,Risacher 26' 3PT,-168,205,0,0,0,0,1,1,0,1610612737,1642258,3,0,,1610612738,20000,3,1,22400001
9,2024-11-13T00:11:30.000Z,11:13,Tatum 21' Pull-Up,40,200,0,0,0,0,2,2,0,1610612738,201935,3,0,,1610612737,20000,0,1,22400001
"""


class TestDatanbaAdapter(unittest.TestCase):
    def setUp(self):
        self.bulk_dir, self.db_path, self.conn = _temp_bulk_setup()
        self._orig_bulk = bulk.BULK_DIR
        bulk.BULK_DIR = self.bulk_dir
        _write_archive(self.bulk_dir, "datanba", "2024-25", DATANBA_CSV)
        _seed_teams(self.conn)
        upsert_game(self.conn, {
            "game_id": "0022400001", "season": "2024-25",
            "game_date": "2024-11-12",
            "home_team_id": HOME, "away_team_id": AWAY,
            "home_score": 100, "away_score": 99,
            "has_tracking": 0, "has_video": 0,
        })

    def tearDown(self):
        bulk.BULK_DIR = self._orig_bulk
        self.conn.close()

    def test_filters_period_markers(self):
        result = ingest_datanba(self.conn, "2024-25")
        # 3 rows but evt=2 is etype=12 (period start) → filtered.
        self.assertEqual(result["moments"], 2)

    def test_coordinates_converted_to_feet(self):
        ingest_datanba(self.conn, "2024-25")
        row = self.conn.execute(
            "SELECT x, y, source FROM tracking_moments WHERE event_id = 7"
        ).fetchone()
        # locX=-168, locY=205 in tenths of foot → -16.8, 20.5 ft
        self.assertAlmostEqual(row["x"], -16.8)
        self.assertAlmostEqual(row["y"], 20.5)
        self.assertEqual(row["source"], "data_nba_event")

    def test_replace_only_affects_own_source(self):
        # Pre-seed a synthetic SportVU row for the same game.
        self.conn.execute(
            "INSERT INTO tracking_moments (game_id, event_id, period, game_clock, "
            "player_id, team_id, x, y, z, source, confidence) "
            "VALUES ('0022400001', 99, 1, 600.0, 1642258, 1610612737, 0, 0, 0, 'sportvu', 1.0)"
        )
        self.conn.commit()
        ingest_datanba(self.conn, "2024-25")
        ingest_datanba(self.conn, "2024-25")  # idempotent reload
        sportvu_count = self.conn.execute(
            "SELECT COUNT(*) FROM tracking_moments WHERE source = 'sportvu'"
        ).fetchone()[0]
        self.assertEqual(sportvu_count, 1, "SportVU row should be untouched")


# ---------------------------------------------------------------------------
# shotdetail
# ---------------------------------------------------------------------------

SHOTDETAIL_CSV = """GRID_TYPE,GAME_ID,GAME_EVENT_ID,PLAYER_ID,PLAYER_NAME,TEAM_ID,TEAM_NAME,PERIOD,MINUTES_REMAINING,SECONDS_REMAINING,EVENT_TYPE,ACTION_TYPE,SHOT_TYPE,SHOT_ZONE_BASIC,SHOT_ZONE_AREA,SHOT_ZONE_RANGE,SHOT_DISTANCE,LOC_X,LOC_Y,SHOT_ATTEMPTED_FLAG,SHOT_MADE_FLAG,GAME_DATE,HTM,VTM
Shot Chart Detail,22400001,7,1642258,Zaccharie Risacher,1610612737,Atlanta Hawks,1,11,43,Missed Shot,Jump Shot,3PT Field Goal,Above the Break 3,Left Side Center(LC),24+ ft.,26,-168,205,1,0,20241112,ATL,BOS
Shot Chart Detail,22400001,9,201935,Jayson Tatum,1610612738,Boston Celtics,1,11,13,Made Shot,Pull-Up,2PT Field Goal,Mid-Range,Right Side(R),16-24 ft.,21,40,200,1,1,20241112,ATL,BOS
"""


class TestShotdetailAdapter(unittest.TestCase):
    def setUp(self):
        self.bulk_dir, self.db_path, self.conn = _temp_bulk_setup()
        self._orig_bulk = bulk.BULK_DIR
        bulk.BULK_DIR = self.bulk_dir
        _write_archive(self.bulk_dir, "shotdetail", "2024-25", SHOTDETAIL_CSV)
        _seed_teams(self.conn)  # gives ATL/BOS abbreviations for HTM/VTM lookup

    def tearDown(self):
        bulk.BULK_DIR = self._orig_bulk
        self.conn.close()

    def test_writes_shots_and_fixes_game_metadata(self):
        result = ingest_shotdetail(self.conn, "2024-25")
        self.assertEqual(result["shots"], 2)

        # Game metadata should now have correct home/away from HTM/VTM.
        game = self.conn.execute(
            "SELECT home_team_id, away_team_id, game_date FROM games WHERE game_id = '0022400001'"
        ).fetchone()
        self.assertEqual(game["home_team_id"], HOME)  # ATL
        self.assertEqual(game["away_team_id"], AWAY)  # BOS
        self.assertEqual(game["game_date"], "2024-11-12")

        shot = self.conn.execute(
            "SELECT shot_zone_basic, made_flag FROM shot_charts WHERE event_id = 9"
        ).fetchone()
        self.assertEqual(shot["shot_zone_basic"], "Mid-Range")
        self.assertEqual(shot["made_flag"], 1)


# ---------------------------------------------------------------------------
# matchups
# ---------------------------------------------------------------------------

MATCHUPS_CSV = """game_id,away_team_id,home_team_id,team_id,team_name,team_city,team_tricode,team_slug,person_id,first_name,family_name,name_i,player_slug,position,comment,jersey_num,matchups_person_id,matchups_first_name,matchups_family_name,matchups_name_i,matchups_player_slug,matchups_jersey_num,matchup_minutes,matchup_minutes_sort,partial_possessions,percentage_defender_total_time,percentage_offensive_total_time,percentage_total_time_both_on,switches_on,player_points,team_points,matchup_assists,matchup_potential_assists,matchup_turnovers,matchup_blocks,matchup_field_goals_made,matchup_field_goals_attempted,matchup_field_goals_percentage,matchup_three_pointers_made,matchup_three_pointers_attempted,matchup_three_pointers_percentage,help_blocks,help_field_goals_made,help_field_goals_attempted,help_field_goals_percentage,matchup_free_throws_made,matchup_free_throws_attempted,shooting_fouls
22400001,1610612737,1610612738,1610612738,Celtics,Boston,BOS,celtics,201935,Jayson,Tatum,J. Tatum,jayson-tatum,F,,0,1642258,Zaccharie,Risacher,Z. Risacher,zaccharie-risacher,7,2:30,150,12.5,0.5,0.4,0.3,2,5,30,1,0,0,1,2,5,0.4,1,3,0.33,0,0,0,0,1,2,1
22400001,1610612737,1610612738,1610612737,Hawks,Atlanta,ATL,hawks,1642258,Zaccharie,Risacher,Z. Risacher,zaccharie-risacher,F,,7,201935,Jayson,Tatum,J. Tatum,jayson-tatum,0,2:30,150,12.5,0.5,0.4,0.3,2,8,30,2,0,1,0,3,7,0.43,1,4,0.25,0,0,0,0,1,2,0
"""


class TestMatchupsAdapter(unittest.TestCase):
    def setUp(self):
        self.bulk_dir, self.db_path, self.conn = _temp_bulk_setup()
        self._orig_bulk = bulk.BULK_DIR
        bulk.BULK_DIR = self.bulk_dir
        _write_archive(self.bulk_dir, "matchups", "2024-25", MATCHUPS_CSV)

    def tearDown(self):
        bulk.BULK_DIR = self._orig_bulk
        self.conn.close()

    def test_loads_matchups_with_bootstrap(self):
        result = ingest_matchups(self.conn, "2024-25")
        self.assertEqual(result["rows"], 2)

        rows = self.conn.execute(
            "SELECT defender_id, offender_id, player_points, switches_on "
            "FROM player_matchups ORDER BY defender_id"
        ).fetchall()
        self.assertEqual(len(rows), 2)
        self.assertEqual({r["defender_id"] for r in rows}, {1642258, 201935})

        # Both players auto-upserted.
        players = self.conn.execute("SELECT COUNT(*) FROM players").fetchone()[0]
        self.assertEqual(players, 2)

    def test_dedupe_within_game(self):
        # Insert twice — same (game, defender, offender) keys must collapse.
        ingest_matchups(self.conn, "2024-25")
        n = self.conn.execute("SELECT COUNT(*) FROM player_matchups").fetchone()[0]
        ingest_matchups(self.conn, "2024-25")
        n2 = self.conn.execute("SELECT COUNT(*) FROM player_matchups").fetchone()[0]
        self.assertEqual(n, n2)


# ---------------------------------------------------------------------------
# Schema migration
# ---------------------------------------------------------------------------

class TestMigration(unittest.TestCase):
    def test_apply_column_migrations_is_idempotent(self):
        _, db_path, conn = _temp_bulk_setup()
        try:
            _apply_column_migrations(conn)  # second time — must not raise
            conn.commit()
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(possession_events)")}
            self.assertIn("start_type", cols)
            self.assertIn("video_url", cols)
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
