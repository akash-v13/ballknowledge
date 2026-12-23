"""
db/database.py — Database connection manager and query helpers.
All ingestion scripts import from here.
"""

import sqlite3
import logging
import pathlib
from contextlib import contextmanager

logger = logging.getLogger(__name__)

DB_PATH = pathlib.Path(__file__).parent / "nba_platform.db"
SCHEMA_PATH = pathlib.Path(__file__).parent / "schema.sql"


def get_connection(db_path: pathlib.Path = DB_PATH) -> sqlite3.Connection:
    """Return a connection with row_factory and FK enforcement on."""
    # FastAPI may open a request's connection on one thread and use it on another.
    # That is safe here because no connection is ever used by two threads at once.
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


@contextmanager
def transaction(db_path: pathlib.Path = DB_PATH):
    """Context manager — commits on exit, rolls back on exception."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: pathlib.Path = DB_PATH) -> None:
    """Create all tables and indexes from schema.sql; apply column migrations
    and seed the 30 NBA teams so identity (abbreviation, full_name) is always
    populated regardless of which ingestion path runs first."""
    schema = SCHEMA_PATH.read_text()
    conn = get_connection(db_path)
    try:
        conn.executescript(schema)
        _apply_column_migrations(conn)
        seed_teams(conn)
        conn.commit()
        logger.info("Database initialised at %s", db_path)
    finally:
        conn.close()


def _apply_column_migrations(conn: sqlite3.Connection) -> None:
    """
    Idempotently add columns introduced after a table's original CREATE.
    SQLite's CREATE TABLE IF NOT EXISTS won't add new columns to a table that
    already exists — this fills that gap for long-running databases.
    """
    pe_cols = {row["name"] for row in conn.execute("PRAGMA table_info(possession_events)")}
    if "start_type" not in pe_cols:
        conn.execute("ALTER TABLE possession_events ADD COLUMN start_type TEXT")
    if "video_url" not in pe_cols:
        conn.execute("ALTER TABLE possession_events ADD COLUMN video_url TEXT")

    syn_cols = {row["name"] for row in conn.execute("PRAGMA table_info(synergy_play_types)")}
    if "poss" not in syn_cols:
        conn.execute("ALTER TABLE synergy_play_types ADD COLUMN poss INTEGER")
    if "score_pct" not in syn_cols:
        conn.execute("ALTER TABLE synergy_play_types ADD COLUMN score_pct REAL")

    pss_cols = {row["name"] for row in conn.execute("PRAGMA table_info(player_season_stats)")}
    if "minutes" not in pss_cols:
        conn.execute("ALTER TABLE player_season_stats ADD COLUMN minutes REAL")
    if "potential_ast" not in pss_cols:
        conn.execute("ALTER TABLE player_season_stats ADD COLUMN potential_ast INTEGER")


# ---------------------------------------------------------------------------
# NBA team seed data
# ---------------------------------------------------------------------------
#
# Canonical 30-team registry. NBA team_ids are stable historical identifiers
# (1610612737-1610612766). This list is the source of truth for team identity
# (abbreviation + full_name + conference + division), independent of any
# ingestion path. seed_teams(conn) is called from init_db() so the teams
# table always carries this data regardless of which ingestion ran first.
#
# Defensive seeding rule: only backfill columns that are NULL/empty. If a user
# has manually edited a team row, their changes are preserved.

NBA_TEAMS: list[dict] = [
    {"team_id": 1610612737, "abbreviation": "ATL", "full_name": "Atlanta Hawks",          "conference": "East", "division": "Southeast"},
    {"team_id": 1610612738, "abbreviation": "BOS", "full_name": "Boston Celtics",         "conference": "East", "division": "Atlantic"},
    {"team_id": 1610612739, "abbreviation": "CLE", "full_name": "Cleveland Cavaliers",    "conference": "East", "division": "Central"},
    {"team_id": 1610612740, "abbreviation": "NOP", "full_name": "New Orleans Pelicans",   "conference": "West", "division": "Southwest"},
    {"team_id": 1610612741, "abbreviation": "CHI", "full_name": "Chicago Bulls",          "conference": "East", "division": "Central"},
    {"team_id": 1610612742, "abbreviation": "DAL", "full_name": "Dallas Mavericks",       "conference": "West", "division": "Southwest"},
    {"team_id": 1610612743, "abbreviation": "DEN", "full_name": "Denver Nuggets",         "conference": "West", "division": "Northwest"},
    {"team_id": 1610612744, "abbreviation": "GSW", "full_name": "Golden State Warriors",  "conference": "West", "division": "Pacific"},
    {"team_id": 1610612745, "abbreviation": "HOU", "full_name": "Houston Rockets",        "conference": "West", "division": "Southwest"},
    {"team_id": 1610612746, "abbreviation": "LAC", "full_name": "LA Clippers",            "conference": "West", "division": "Pacific"},
    {"team_id": 1610612747, "abbreviation": "LAL", "full_name": "Los Angeles Lakers",     "conference": "West", "division": "Pacific"},
    {"team_id": 1610612748, "abbreviation": "MIA", "full_name": "Miami Heat",             "conference": "East", "division": "Southeast"},
    {"team_id": 1610612749, "abbreviation": "MIL", "full_name": "Milwaukee Bucks",        "conference": "East", "division": "Central"},
    {"team_id": 1610612750, "abbreviation": "MIN", "full_name": "Minnesota Timberwolves", "conference": "West", "division": "Northwest"},
    {"team_id": 1610612751, "abbreviation": "BKN", "full_name": "Brooklyn Nets",          "conference": "East", "division": "Atlantic"},
    {"team_id": 1610612752, "abbreviation": "NYK", "full_name": "New York Knicks",        "conference": "East", "division": "Atlantic"},
    {"team_id": 1610612753, "abbreviation": "ORL", "full_name": "Orlando Magic",          "conference": "East", "division": "Southeast"},
    {"team_id": 1610612754, "abbreviation": "IND", "full_name": "Indiana Pacers",         "conference": "East", "division": "Central"},
    {"team_id": 1610612755, "abbreviation": "PHI", "full_name": "Philadelphia 76ers",     "conference": "East", "division": "Atlantic"},
    {"team_id": 1610612756, "abbreviation": "PHX", "full_name": "Phoenix Suns",           "conference": "West", "division": "Pacific"},
    {"team_id": 1610612757, "abbreviation": "POR", "full_name": "Portland Trail Blazers", "conference": "West", "division": "Northwest"},
    {"team_id": 1610612758, "abbreviation": "SAC", "full_name": "Sacramento Kings",       "conference": "West", "division": "Pacific"},
    {"team_id": 1610612759, "abbreviation": "SAS", "full_name": "San Antonio Spurs",      "conference": "West", "division": "Southwest"},
    {"team_id": 1610612760, "abbreviation": "OKC", "full_name": "Oklahoma City Thunder",  "conference": "West", "division": "Northwest"},
    {"team_id": 1610612761, "abbreviation": "TOR", "full_name": "Toronto Raptors",        "conference": "East", "division": "Atlantic"},
    {"team_id": 1610612762, "abbreviation": "UTA", "full_name": "Utah Jazz",              "conference": "West", "division": "Northwest"},
    {"team_id": 1610612763, "abbreviation": "MEM", "full_name": "Memphis Grizzlies",      "conference": "West", "division": "Southwest"},
    {"team_id": 1610612764, "abbreviation": "WAS", "full_name": "Washington Wizards",     "conference": "East", "division": "Southeast"},
    {"team_id": 1610612765, "abbreviation": "DET", "full_name": "Detroit Pistons",        "conference": "East", "division": "Central"},
    {"team_id": 1610612766, "abbreviation": "CHA", "full_name": "Charlotte Hornets",      "conference": "East", "division": "Southeast"},
]


def seed_teams(conn: sqlite3.Connection) -> None:
    """
    Idempotently ensure all 30 NBA teams exist with proper identity strings.
    Insert missing teams; only backfill columns that are NULL or empty on
    existing rows so manual edits aren't clobbered.
    """
    for t in NBA_TEAMS:
        conn.execute(
            """
            INSERT INTO teams (team_id, abbreviation, full_name, conference, division)
            VALUES (:team_id, :abbreviation, :full_name, :conference, :division)
            ON CONFLICT(team_id) DO UPDATE SET
              abbreviation = CASE
                WHEN teams.abbreviation IS NULL OR teams.abbreviation = ''
                THEN excluded.abbreviation ELSE teams.abbreviation END,
              full_name = CASE
                WHEN teams.full_name IS NULL OR teams.full_name = ''
                THEN excluded.full_name ELSE teams.full_name END,
              conference = COALESCE(teams.conference, excluded.conference),
              division   = COALESCE(teams.division,   excluded.division)
            """,
            t,
        )


# ---------------------------------------------------------------------------
# Upsert helpers
# ---------------------------------------------------------------------------

def upsert_team(conn: sqlite3.Connection, row: dict) -> None:
    conn.execute(
        """
        INSERT INTO teams (team_id, abbreviation, full_name, conference, division)
        VALUES (:team_id, :abbreviation, :full_name, :conference, :division)
        ON CONFLICT(team_id) DO UPDATE SET
            abbreviation = excluded.abbreviation,
            full_name    = excluded.full_name,
            conference   = excluded.conference,
            division     = excluded.division
        """,
        row,
    )


def upsert_player(conn: sqlite3.Connection, row: dict) -> None:
    conn.execute(
        """
        INSERT INTO players
            (player_id, first_name, last_name, is_active, height_in, weight_lb, position)
        VALUES
            (:player_id, :first_name, :last_name, :is_active, :height_in, :weight_lb, :position)
        ON CONFLICT(player_id) DO UPDATE SET
            first_name = excluded.first_name,
            last_name  = excluded.last_name,
            is_active  = excluded.is_active,
            position   = excluded.position
        """,
        row,
    )


def upsert_game(conn: sqlite3.Connection, row: dict) -> None:
    conn.execute(
        """
        INSERT INTO games
            (game_id, season, game_date, home_team_id, away_team_id,
             home_score, away_score, has_tracking, has_video)
        VALUES
            (:game_id, :season, :game_date, :home_team_id, :away_team_id,
             :home_score, :away_score, :has_tracking, :has_video)
        ON CONFLICT(game_id) DO UPDATE SET
            home_score   = excluded.home_score,
            away_score   = excluded.away_score,
            has_tracking = excluded.has_tracking,
            has_video    = excluded.has_video
        """,
        row,
    )


def insert_pbp_rows(conn: sqlite3.Connection, rows: list[dict]) -> int:
    """Bulk insert PBP rows, skipping duplicates. Returns inserted count."""
    before = conn.execute("SELECT COUNT(*) FROM play_by_play").fetchone()[0]
    conn.executemany(
        """
        INSERT OR IGNORE INTO play_by_play
            (game_id, event_id, period, clock, clock_seconds, action_type,
             sub_type, qualifiers, player1_id, player2_id, team_id,
             shot_result, x_legacy, y_legacy, score_home, score_away)
        VALUES
            (:game_id, :event_id, :period, :clock, :clock_seconds, :action_type,
             :sub_type, :qualifiers, :player1_id, :player2_id, :team_id,
             :shot_result, :x_legacy, :y_legacy, :score_home, :score_away)
        """,
        rows,
    )
    after = conn.execute("SELECT COUNT(*) FROM play_by_play").fetchone()[0]
    return after - before


def upsert_lineup_stat(conn: sqlite3.Connection, row: dict) -> None:
    conn.execute(
        """
        INSERT INTO lineup_stats
            (lineup_key, season, player_ids, gp, min, off_rating, def_rating,
             net_rating, pace, ts_pct, ast_pct, reb_pct, pie)
        VALUES
            (:lineup_key, :season, :player_ids, :gp, :min, :off_rating, :def_rating,
             :net_rating, :pace, :ts_pct, :ast_pct, :reb_pct, :pie)
        ON CONFLICT(lineup_key, season) DO UPDATE SET
            gp         = excluded.gp,
            min        = excluded.min,
            off_rating = excluded.off_rating,
            def_rating = excluded.def_rating,
            net_rating = excluded.net_rating,
            pace       = excluded.pace,
            ts_pct     = excluded.ts_pct,
            ast_pct    = excluded.ast_pct,
            reb_pct    = excluded.reb_pct,
            pie        = excluded.pie
        """,
        row,
    )


def upsert_synergy_row(conn: sqlite3.Connection, row: dict) -> None:
    conn.execute(
        """
        INSERT INTO synergy_play_types
            (player_id, team_id, season, play_type, type_grouping,
             poss_pg, ppp, efg_pct, fg_pct, tov_pct, percentile, poss, score_pct)
        VALUES
            (:player_id, :team_id, :season, :play_type, :type_grouping,
             :poss_pg, :ppp, :efg_pct, :fg_pct, :tov_pct, :percentile, :poss, :score_pct)
        ON CONFLICT(player_id, season, play_type, type_grouping) DO UPDATE SET
            team_id    = excluded.team_id,
            poss       = excluded.poss,
            score_pct  = excluded.score_pct,
            poss_pg    = excluded.poss_pg,
            ppp        = excluded.ppp,
            efg_pct    = excluded.efg_pct,
            fg_pct     = excluded.fg_pct,
            tov_pct    = excluded.tov_pct,
            percentile = excluded.percentile
        """,
        {"poss": None, "score_pct": None, **row},
    )


def upsert_team_play_type(conn: sqlite3.Connection, row: dict) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO team_play_types (team_id, season, play_type, poss, ppp, score_pct)
        VALUES (:team_id, :season, :play_type, :poss, :ppp, :score_pct)
        """,
        row,
    )


def upsert_pass_row(conn: sqlite3.Connection, row: dict) -> None:
    conn.execute(
        """
        INSERT INTO pass_tracking
            (passer_id, receiver_id, season, frequency, passes_pg, ast_pg, fga_pg, fg_pct)
        VALUES
            (:passer_id, :receiver_id, :season, :frequency, :passes_pg, :ast_pg, :fga_pg, :fg_pct)
        ON CONFLICT(passer_id, receiver_id, season) DO UPDATE SET
            frequency  = excluded.frequency,
            passes_pg  = excluded.passes_pg,
            ast_pg     = excluded.ast_pg,
            fga_pg     = excluded.fga_pg,
            fg_pct     = excluded.fg_pct
        """,
        row,
    )


def upsert_player_season_stat(conn: sqlite3.Connection, row: dict) -> None:
    conn.execute(
        """
        INSERT INTO player_season_stats
            (player_id, team_id, season, gp, pts_pg, reb_pg, ast_pg,
             fg_pct, fg3_pct, ts_pct, usg_pct, def_rating, minutes, potential_ast)
        VALUES
            (:player_id, :team_id, :season, :gp, :pts_pg, :reb_pg, :ast_pg,
             :fg_pct, :fg3_pct, :ts_pct, :usg_pct, :def_rating, :minutes, :potential_ast)
        ON CONFLICT(player_id, team_id, season) DO UPDATE SET
            gp         = excluded.gp,
            pts_pg     = excluded.pts_pg,
            reb_pg     = excluded.reb_pg,
            ast_pg     = excluded.ast_pg,
            fg_pct     = excluded.fg_pct,
            fg3_pct    = excluded.fg3_pct,
            ts_pct     = excluded.ts_pct,
            usg_pct    = excluded.usg_pct,
            def_rating = excluded.def_rating,
            minutes       = COALESCE(excluded.minutes, minutes),
            potential_ast = COALESCE(excluded.potential_ast, potential_ast)
        """,
        {"minutes": None, "potential_ast": None, **row},
    )


def insert_tracking_moments(conn: sqlite3.Connection, rows: list[dict]) -> int:
    """Bulk insert tracking moments. Returns inserted count."""
    before = conn.execute("SELECT COUNT(*) FROM tracking_moments").fetchone()[0]
    conn.executemany(
        """
        INSERT INTO tracking_moments
            (game_id, event_id, period, game_clock, shot_clock,
             player_id, team_id, x, y, z, source, confidence)
        VALUES
            (:game_id, :event_id, :period, :game_clock, :shot_clock,
             :player_id, :team_id, :x, :y, :z, :source, :confidence)
        """,
        rows,
    )
    after = conn.execute("SELECT COUNT(*) FROM tracking_moments").fetchone()[0]
    return after - before


def replace_game_lineups(
    conn: sqlite3.Connection, game_id: str, rows: list[dict]
) -> int:
    """
    Replace all stints for a game. Idempotent — re-running the deriver
    overwrites previous output rather than appending duplicates.
    Returns inserted count.
    """
    conn.execute("DELETE FROM game_lineups WHERE game_id = ?", (game_id,))
    conn.executemany(
        """
        INSERT INTO game_lineups
            (game_id, team_id, period, start_clock_s, end_clock_s,
             player_ids, lineup_key)
        VALUES
            (:game_id, :team_id, :period, :start_clock_s, :end_clock_s,
             :player_ids, :lineup_key)
        """,
        rows,
    )
    return len(rows)


def replace_possession_events(
    conn: sqlite3.Connection, game_id: str, rows: list[dict]
) -> int:
    """
    Replace all possessions for a game. Idempotent.
    Rows may omit `start_type` / `video_url` — they default to NULL.
    Returns inserted count.
    """
    for r in rows:
        r.setdefault("start_type", None)
        r.setdefault("video_url", None)
    conn.execute("DELETE FROM possession_events WHERE game_id = ?", (game_id,))
    conn.executemany(
        """
        INSERT INTO possession_events
            (game_id, offense_team_id, defense_team_id, period,
             start_clock_s, end_clock_s,
             offense_lineup_key, defense_lineup_key,
             play_type, play_type_source, outcome, points, terminal_event_id,
             start_type, video_url)
        VALUES
            (:game_id, :offense_team_id, :defense_team_id, :period,
             :start_clock_s, :end_clock_s,
             :offense_lineup_key, :defense_lineup_key,
             :play_type, :play_type_source, :outcome, :points, :terminal_event_id,
             :start_type, :video_url)
        """,
        rows,
    )
    return len(rows)


def replace_tracking_moments_by_source(
    conn: sqlite3.Connection, game_id: str, source: str, rows: list[dict]
) -> int:
    """
    Replace tracking moments for one (game, source) pair. Idempotent — bulk
    re-ingestion overwrites previous output for that source without touching
    rows from other sources (e.g. SportVU).
    """
    conn.execute(
        "DELETE FROM tracking_moments WHERE game_id = ? AND source = ?",
        (game_id, source),
    )
    if not rows:
        return 0
    conn.executemany(
        """
        INSERT INTO tracking_moments
            (game_id, event_id, period, game_clock, shot_clock,
             player_id, team_id, x, y, z, source, confidence)
        VALUES
            (:game_id, :event_id, :period, :game_clock, :shot_clock,
             :player_id, :team_id, :x, :y, :z, :source, :confidence)
        """,
        rows,
    )
    return len(rows)


def replace_shot_charts(
    conn: sqlite3.Connection, game_id: str, rows: list[dict]
) -> int:
    """Replace all shot_charts rows for a game. Idempotent."""
    conn.execute("DELETE FROM shot_charts WHERE game_id = ?", (game_id,))
    if not rows:
        return 0
    conn.executemany(
        """
        INSERT INTO shot_charts
            (game_id, event_id, player_id, team_id, period,
             minutes_remaining, seconds_remaining,
             action_type, shot_type, shot_zone_basic, shot_zone_area, shot_zone_range,
             shot_distance, loc_x, loc_y, made_flag)
        VALUES
            (:game_id, :event_id, :player_id, :team_id, :period,
             :minutes_remaining, :seconds_remaining,
             :action_type, :shot_type, :shot_zone_basic, :shot_zone_area, :shot_zone_range,
             :shot_distance, :loc_x, :loc_y, :made_flag)
        """,
        rows,
    )
    return len(rows)


def upsert_play(conn: sqlite3.Connection, row: dict) -> None:
    """
    Insert/update a single play. `row` matches the columns of the `plays`
    table; the JSON-encoded fields (role_actions, shooters, frames) must
    already be json.dumps-serialized strings.
    """
    conn.execute(
        """
        INSERT INTO plays
            (play_id, name, family, team, season, source_page,
             description, role_actions, shooters, frames)
        VALUES
            (:play_id, :name, :family, :team, :season, :source_page,
             :description, :role_actions, :shooters, :frames)
        ON CONFLICT(play_id) DO UPDATE SET
            name         = excluded.name,
            family       = excluded.family,
            team         = excluded.team,
            season       = excluded.season,
            source_page  = excluded.source_page,
            description  = excluded.description,
            role_actions = excluded.role_actions,
            shooters     = excluded.shooters,
            frames       = excluded.frames
        """,
        row,
    )


def replace_player_matchups(
    conn: sqlite3.Connection, game_id: str, rows: list[dict]
) -> int:
    """Replace all player_matchups rows for a game. Idempotent."""
    conn.execute("DELETE FROM player_matchups WHERE game_id = ?", (game_id,))
    if not rows:
        return 0
    conn.executemany(
        """
        INSERT INTO player_matchups
            (game_id, defender_id, defender_team_id, offender_id,
             matchup_minutes, partial_possessions, switches_on,
             player_points, matchup_assists, matchup_turnovers, matchup_blocks,
             matchup_fgm, matchup_fga, matchup_fg3m, matchup_fg3a,
             matchup_ftm, matchup_fta, shooting_fouls)
        VALUES
            (:game_id, :defender_id, :defender_team_id, :offender_id,
             :matchup_minutes, :partial_possessions, :switches_on,
             :player_points, :matchup_assists, :matchup_turnovers, :matchup_blocks,
             :matchup_fgm, :matchup_fga, :matchup_fg3m, :matchup_fg3a,
             :matchup_ftm, :matchup_fta, :shooting_fouls)
        """,
        rows,
    )
    return len(rows)


# ---------------------------------------------------------------------------
# Query helpers
# ---------------------------------------------------------------------------

def get_lineup_stats(conn: sqlite3.Connection, season: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM lineup_stats WHERE season = ? ORDER BY net_rating DESC",
        (season,),
    ).fetchall()


def get_player_synergy(
    conn: sqlite3.Connection, player_id: int, season: str
) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT play_type, ppp, efg_pct, fg_pct, tov_pct, percentile
        FROM synergy_play_types
        WHERE player_id = ? AND season = ? AND type_grouping = 'offensive'
        ORDER BY ppp DESC
        """,
        (player_id, season),
    ).fetchall()


def get_pass_connections(
    conn: sqlite3.Connection, player_id: int, season: str
) -> list[sqlite3.Row]:
    """Return all pass connections for a player, ordered by fg_pct."""
    return conn.execute(
        """
        SELECT pt.*, p.first_name || ' ' || p.last_name AS receiver_name
        FROM pass_tracking pt
        JOIN players p ON p.player_id = pt.receiver_id
        WHERE pt.passer_id = ? AND pt.season = ?
        ORDER BY pt.fg_pct DESC
        """,
        (player_id, season),
    ).fetchall()
