-- =============================================================================
-- NBA Analytics Platform — SQLite Schema
-- =============================================================================
-- Layers:
--   L1  Reference       teams, players, rosters
--   L2  Game & Events   games, play_by_play, game_lineups
--   L3  Tracking        tracking_moments, possession_events
--   L4  Analytics       lineup_stats, synergy_play_types, pass_tracking,
--                       player_season_stats
--   L5  Video Pipeline  video_clips, video_frames, video_detections,
--                       video_player_positions
-- =============================================================================

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

-- =============================================================================
-- L1 — REFERENCE DATA
-- =============================================================================

CREATE TABLE IF NOT EXISTS teams (
    team_id      INTEGER PRIMARY KEY,   -- NBA official ID e.g. 1610612741
    abbreviation TEXT    NOT NULL,      -- CHI, LAL …
    full_name    TEXT    NOT NULL,
    conference   TEXT,                  -- East / West
    division     TEXT,
    created_at   TEXT    DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS players (
    player_id  INTEGER PRIMARY KEY,    -- NBA official player ID
    first_name TEXT    NOT NULL,
    last_name  TEXT    NOT NULL,
    is_active  INTEGER NOT NULL DEFAULT 1,  -- SQLite has no BOOLEAN
    height_in  INTEGER,
    weight_lb  INTEGER,
    position   TEXT,                   -- G / F / C
    created_at TEXT    DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS rosters (
    roster_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id     INTEGER NOT NULL REFERENCES players(player_id),
    team_id       INTEGER NOT NULL REFERENCES teams(team_id),
    season        TEXT    NOT NULL,    -- 2023-24
    jersey_number TEXT,
    start_date    TEXT,
    end_date      TEXT,                -- NULL = currently rostered
    UNIQUE (player_id, team_id, season)
);

CREATE INDEX IF NOT EXISTS idx_rosters_season   ON rosters(season);
CREATE INDEX IF NOT EXISTS idx_rosters_team     ON rosters(team_id);
CREATE INDEX IF NOT EXISTS idx_rosters_player   ON rosters(player_id);

-- =============================================================================
-- L2 — GAME & EVENT DATA
-- =============================================================================

CREATE TABLE IF NOT EXISTS games (
    game_id      TEXT    PRIMARY KEY,  -- 0022300740 (NBA format)
    season       TEXT    NOT NULL,
    game_date    TEXT    NOT NULL,
    home_team_id INTEGER NOT NULL REFERENCES teams(team_id),
    away_team_id INTEGER NOT NULL REFERENCES teams(team_id),
    home_score   INTEGER,
    away_score   INTEGER,
    has_tracking INTEGER NOT NULL DEFAULT 0,  -- sportvu or video-derived moments
    has_video    INTEGER NOT NULL DEFAULT 0,  -- clip ingested
    created_at   TEXT    DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_games_season    ON games(season);
CREATE INDEX IF NOT EXISTS idx_games_date      ON games(game_date);
CREATE INDEX IF NOT EXISTS idx_games_home_team ON games(home_team_id);
CREATE INDEX IF NOT EXISTS idx_games_away_team ON games(away_team_id);

CREATE TABLE IF NOT EXISTS play_by_play (
    pbp_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id       TEXT    NOT NULL REFERENCES games(game_id),
    event_id      INTEGER NOT NULL,    -- NBA event sequence number; joins tracking_moments
    period        INTEGER NOT NULL,
    clock         TEXT,                -- PT07M14.00S ISO 8601
    clock_seconds REAL,               -- parsed float — easier for range queries
    action_type   TEXT,               -- 2pt / 3pt / rebound / foul / turnover …
    sub_type      TEXT,               -- driving layup / hook shot …
    qualifiers    TEXT,               -- JSON array e.g. '["pointsinthepaint","fastbreak"]'
    player1_id    INTEGER REFERENCES players(player_id),   -- primary actor
    player2_id    INTEGER REFERENCES players(player_id),   -- secondary (assist, screen)
    team_id       INTEGER REFERENCES teams(team_id),
    shot_result   TEXT,               -- Made / Missed / NULL
    x_legacy      REAL,               -- shot location X (tenths of foot from hoop)
    y_legacy      REAL,
    score_home    INTEGER,
    score_away    INTEGER,
    UNIQUE (game_id, event_id)
);

CREATE INDEX IF NOT EXISTS idx_pbp_game         ON play_by_play(game_id);
CREATE INDEX IF NOT EXISTS idx_pbp_event        ON play_by_play(game_id, event_id);
CREATE INDEX IF NOT EXISTS idx_pbp_player1      ON play_by_play(player1_id);
CREATE INDEX IF NOT EXISTS idx_pbp_action_type  ON play_by_play(action_type);

CREATE TABLE IF NOT EXISTS game_lineups (
    stint_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id      TEXT    NOT NULL REFERENCES games(game_id),
    team_id      INTEGER NOT NULL REFERENCES teams(team_id),
    period       INTEGER NOT NULL,
    start_clock_s REAL   NOT NULL,
    end_clock_s   REAL   NOT NULL,
    player_ids   TEXT    NOT NULL,    -- JSON array of 5 player IDs
    lineup_key   TEXT    NOT NULL     -- sorted IDs joined by '-'; FK to lineup_stats
);

CREATE INDEX IF NOT EXISTS idx_gl_game       ON game_lineups(game_id);
CREATE INDEX IF NOT EXISTS idx_gl_lineup_key ON game_lineups(lineup_key);
CREATE INDEX IF NOT EXISTS idx_gl_team       ON game_lineups(team_id);

-- =============================================================================
-- L3 — TRACKING DATA
-- =============================================================================

CREATE TABLE IF NOT EXISTS tracking_moments (
    moment_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id      TEXT    NOT NULL REFERENCES games(game_id),
    event_id     INTEGER NOT NULL,    -- joins play_by_play.event_id
    period       INTEGER NOT NULL,
    game_clock   REAL    NOT NULL,    -- seconds remaining in period
    shot_clock   REAL,
    player_id    INTEGER NOT NULL,    -- -1 = ball; FK relaxed for ball rows
    team_id      INTEGER NOT NULL,    -- -1 = ball
    x            REAL    NOT NULL,    -- court feet, origin at corner
    y            REAL    NOT NULL,
    z            REAL    NOT NULL DEFAULT 0,  -- height ft (>0 for ball)
    source       TEXT    NOT NULL,    -- sportvu / video_extracted / synthetic
    confidence   REAL    DEFAULT 1.0  -- detection confidence 0-1 (video only)
);

-- Composite indexes for the two main access patterns
CREATE INDEX IF NOT EXISTS idx_tm_game_event  ON tracking_moments(game_id, event_id);
CREATE INDEX IF NOT EXISTS idx_tm_game_clock  ON tracking_moments(game_id, period, game_clock);
CREATE INDEX IF NOT EXISTS idx_tm_player      ON tracking_moments(player_id);

CREATE TABLE IF NOT EXISTS possession_events (
    possession_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id            TEXT    NOT NULL REFERENCES games(game_id),
    offense_team_id    INTEGER NOT NULL REFERENCES teams(team_id),
    defense_team_id    INTEGER NOT NULL REFERENCES teams(team_id),
    period             INTEGER NOT NULL,
    start_clock_s      REAL    NOT NULL,
    end_clock_s        REAL    NOT NULL,
    offense_lineup_key TEXT,          -- joins lineup_stats
    defense_lineup_key TEXT,
    play_type          TEXT,          -- pick_and_roll / isolation / spot_up …
    play_type_source   TEXT,          -- pbp_inferred / pbpstats / synergy / video_classified / manual
    outcome            TEXT,          -- made_2 / made_3 / missed / turnover / foul
    points             INTEGER NOT NULL DEFAULT 0,
    terminal_event_id  INTEGER,       -- PBP event_id that ended the possession
    start_type         TEXT,          -- pbpstats STARTTYPE: "Off Steal" / "Off Timeout" / etc.
    video_url          TEXT           -- pbpstats per-play video URL (session-scoped)
);

CREATE INDEX IF NOT EXISTS idx_pe_game         ON possession_events(game_id);
CREATE INDEX IF NOT EXISTS idx_pe_lineup_off   ON possession_events(offense_lineup_key);
CREATE INDEX IF NOT EXISTS idx_pe_play_type    ON possession_events(play_type);

-- =============================================================================
-- L4 — ANALYTICS DATA
-- =============================================================================

CREATE TABLE IF NOT EXISTS lineup_stats (
    lineup_key TEXT NOT NULL,         -- sorted player IDs joined by '-'
    season     TEXT NOT NULL,
    player_ids TEXT NOT NULL,         -- JSON array for easy deserialization
    gp         INTEGER,               -- games played together
    min        REAL,
    off_rating REAL,                  -- pts per 100 possessions — ML target
    def_rating REAL,
    net_rating REAL,                  -- primary ML label
    pace       REAL,
    ts_pct     REAL,
    ast_pct    REAL,
    reb_pct    REAL,
    pie        REAL,                  -- player impact estimate
    PRIMARY KEY (lineup_key, season)
);

CREATE INDEX IF NOT EXISTS idx_ls_season      ON lineup_stats(season);
CREATE INDEX IF NOT EXISTS idx_ls_net_rating  ON lineup_stats(net_rating);

CREATE TABLE IF NOT EXISTS synergy_play_types (
    synergy_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id     INTEGER NOT NULL REFERENCES players(player_id),
    team_id       INTEGER NOT NULL REFERENCES teams(team_id),
    season        TEXT    NOT NULL,
    play_type     TEXT    NOT NULL,   -- PRBallHandler / Isolation / Spotup …
    type_grouping TEXT    NOT NULL,   -- offensive / defensive
    poss_pg       REAL,               -- possessions per game
    ppp           REAL,               -- points per possession — key feature
    efg_pct       REAL,
    fg_pct        REAL,
    tov_pct       REAL,
    percentile    REAL,               -- league rank 0-1. NULL when a player's teams were combined
    poss          INTEGER,            -- possessions over the season: how far to trust the rest
    score_pct     REAL,               -- share of possessions with at least one point
    UNIQUE (player_id, season, play_type, type_grouping)
);

-- What each team allows on defence, by play type. Adding up all 30 teams gives
-- the league average.
CREATE TABLE IF NOT EXISTS team_play_types (
    team_id   INTEGER NOT NULL REFERENCES teams(team_id),
    season    TEXT    NOT NULL,
    play_type TEXT    NOT NULL,
    poss      INTEGER NOT NULL,
    ppp       REAL    NOT NULL,
    score_pct REAL    NOT NULL,
    PRIMARY KEY (team_id, season, play_type)
);

CREATE INDEX IF NOT EXISTS idx_syn_player     ON synergy_play_types(player_id);
CREATE INDEX IF NOT EXISTS idx_syn_play_type  ON synergy_play_types(play_type);
CREATE INDEX IF NOT EXISTS idx_syn_season     ON synergy_play_types(season);

CREATE TABLE IF NOT EXISTS pass_tracking (
    pass_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    passer_id   INTEGER NOT NULL REFERENCES players(player_id),
    receiver_id INTEGER NOT NULL REFERENCES players(player_id),
    season      TEXT    NOT NULL,
    frequency   REAL,               -- % of passer's passes to this receiver
    passes_pg   REAL,
    ast_pg      REAL,
    fga_pg      REAL,               -- FGA by receiver off passer passes
    fg_pct      REAL,               -- connection quality signal
    UNIQUE (passer_id, receiver_id, season)
);

CREATE INDEX IF NOT EXISTS idx_pt_passer   ON pass_tracking(passer_id, season);
CREATE INDEX IF NOT EXISTS idx_pt_receiver ON pass_tracking(receiver_id, season);

CREATE TABLE IF NOT EXISTS player_season_stats (
    stat_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id  INTEGER NOT NULL REFERENCES players(player_id),
    team_id    INTEGER NOT NULL REFERENCES teams(team_id),
    season     TEXT    NOT NULL,
    gp         INTEGER,
    pts_pg     REAL,
    reb_pg     REAL,
    ast_pg     REAL,
    fg_pct     REAL,
    fg3_pct    REAL,
    ts_pct     REAL,
    usg_pct    REAL,               -- usage rate — key ML feature
    def_rating REAL,
    minutes       REAL,            -- season total
    potential_ast INTEGER,         -- passes that led to a shot, made or missed, season total
    UNIQUE (player_id, team_id, season)
);

CREATE INDEX IF NOT EXISTS idx_pss_player  ON player_season_stats(player_id);
CREATE INDEX IF NOT EXISTS idx_pss_season  ON player_season_stats(season);

-- Per-shot detail with court coordinates and zone classification.
-- Joins to play_by_play via (game_id, event_id). Sourced from shotdetail bulk.
CREATE TABLE IF NOT EXISTS shot_charts (
    shot_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id          TEXT    NOT NULL REFERENCES games(game_id),
    event_id         INTEGER NOT NULL,         -- joins play_by_play.event_id
    player_id        INTEGER NOT NULL REFERENCES players(player_id),
    team_id          INTEGER NOT NULL REFERENCES teams(team_id),
    period           INTEGER NOT NULL,
    minutes_remaining INTEGER,
    seconds_remaining INTEGER,
    action_type      TEXT,                     -- "Jump Shot" / "Driving Layup" / etc.
    shot_type        TEXT,                     -- "2PT Field Goal" / "3PT Field Goal"
    shot_zone_basic  TEXT,                     -- Restricted Area / In The Paint / etc.
    shot_zone_area   TEXT,                     -- Left / Center / Right
    shot_zone_range  TEXT,                     -- 8-16 ft. / 24+ ft. / etc.
    shot_distance    REAL,                     -- feet to rim
    loc_x            REAL,                     -- court coord (tenths of foot, NBA convention)
    loc_y            REAL,
    made_flag        INTEGER NOT NULL,         -- 0 = missed, 1 = made
    UNIQUE (game_id, event_id)
);

CREATE INDEX IF NOT EXISTS idx_sc_game     ON shot_charts(game_id);
CREATE INDEX IF NOT EXISTS idx_sc_player   ON shot_charts(player_id);
CREATE INDEX IF NOT EXISTS idx_sc_zone     ON shot_charts(shot_zone_basic);

-- Defender-vs-offender per-game matchup splits. Sourced from matchups bulk
-- (only available 2017-18 onward). Captures partial possessions, FG splits,
-- and switches when a specific defender guarded a specific offensive player.
CREATE TABLE IF NOT EXISTS player_matchups (
    matchup_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id             TEXT    NOT NULL REFERENCES games(game_id),
    defender_id         INTEGER NOT NULL REFERENCES players(player_id),
    defender_team_id    INTEGER NOT NULL REFERENCES teams(team_id),
    offender_id         INTEGER NOT NULL REFERENCES players(player_id),
    matchup_minutes     REAL,
    partial_possessions REAL,
    switches_on         INTEGER,
    player_points       INTEGER,                -- points the offender scored vs this defender
    matchup_assists     INTEGER,
    matchup_turnovers   INTEGER,
    matchup_blocks      INTEGER,
    matchup_fgm         INTEGER,
    matchup_fga         INTEGER,
    matchup_fg3m        INTEGER,
    matchup_fg3a        INTEGER,
    matchup_ftm         INTEGER,
    matchup_fta         INTEGER,
    shooting_fouls      INTEGER,
    UNIQUE (game_id, defender_id, offender_id)
);

CREATE INDEX IF NOT EXISTS idx_pm_game      ON player_matchups(game_id);
CREATE INDEX IF NOT EXISTS idx_pm_defender  ON player_matchups(defender_id);
CREATE INDEX IF NOT EXISTS idx_pm_offender  ON player_matchups(offender_id);

-- Named-play library. Each play is one row with its frames + per-role
-- action mappings stored as JSON; YAML files in plays/**/*.yaml are the
-- source of truth and ingestion/load_plays.py is the loader.
CREATE TABLE IF NOT EXISTS plays (
    play_id         TEXT    PRIMARY KEY,        -- atl_bob_3_weak_2018_19
    name            TEXT    NOT NULL,           -- "BOB - 3 Weak"
    family          TEXT,                       -- BOB / SLOB / HC / ATO / EOG
    team            TEXT,                       -- abbreviation, e.g. ATL
    season          TEXT,                       -- e.g. 2018-19
    source_page     INTEGER,
    description     TEXT,
    role_actions    TEXT    NOT NULL,           -- JSON: {"1":{"primary_action":"Spotup",...}, ...}
    shooters        TEXT    NOT NULL,           -- JSON array of role numbers
    frames          TEXT    NOT NULL,           -- JSON array of frame dicts
    created_at      TEXT    DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_plays_team   ON plays(team);
CREATE INDEX IF NOT EXISTS idx_plays_family ON plays(family);
CREATE INDEX IF NOT EXISTS idx_plays_season ON plays(season);

-- =============================================================================
-- L5 — VIDEO PIPELINE
-- =============================================================================

CREATE TABLE IF NOT EXISTS video_clips (
    clip_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id         TEXT    NOT NULL REFERENCES games(game_id),
    period          INTEGER NOT NULL,
    start_clock_s   REAL    NOT NULL,
    end_clock_s     REAL    NOT NULL,
    file_path       TEXT,             -- local or S3 path to .mp4
    resolution      TEXT,             -- 720p / 1080p
    fps             REAL,             -- source video framerate
    status          TEXT    NOT NULL DEFAULT 'pending',
                                      -- pending/downloaded/processing/extracted/failed
    league_pass_url TEXT,             -- source URL (session-scoped, not permanent)
    created_at      TEXT    DEFAULT (datetime('now')),
    updated_at      TEXT    DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_vc_game    ON video_clips(game_id);
CREATE INDEX IF NOT EXISTS idx_vc_status  ON video_clips(status);

CREATE TABLE IF NOT EXISTS video_frames (
    frame_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    clip_id            INTEGER NOT NULL REFERENCES video_clips(clip_id),
    frame_number       INTEGER NOT NULL,
    game_clock_s       REAL,           -- estimated from clip timing
    frame_path         TEXT,           -- path to extracted .jpg
    homography_matrix  TEXT,           -- JSON 3x3 pixel→court mapping
    court_visible      INTEGER NOT NULL DEFAULT 1,
    UNIQUE (clip_id, frame_number)
);

CREATE INDEX IF NOT EXISTS idx_vf_clip ON video_frames(clip_id);

CREATE TABLE IF NOT EXISTS video_detections (
    detection_id INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id     INTEGER NOT NULL REFERENCES video_frames(frame_id),
    bbox_x1      REAL    NOT NULL,
    bbox_y1      REAL    NOT NULL,
    bbox_x2      REAL    NOT NULL,
    bbox_y2      REAL    NOT NULL,
    class        TEXT    NOT NULL,    -- player / ball / referee
    confidence   REAL    NOT NULL,
    track_id     INTEGER,             -- DeepSORT persistent ID across frames
    jersey_ocr   TEXT,               -- OCR'd jersey number if readable
    team_color   TEXT                -- classified jersey color cluster
);

CREATE INDEX IF NOT EXISTS idx_vd_frame    ON video_detections(frame_id);
CREATE INDEX IF NOT EXISTS idx_vd_track    ON video_detections(track_id);
CREATE INDEX IF NOT EXISTS idx_vd_class    ON video_detections(class);

CREATE TABLE IF NOT EXISTS video_player_positions (
    position_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    detection_id        INTEGER NOT NULL REFERENCES video_detections(detection_id),
    frame_id            INTEGER NOT NULL REFERENCES video_frames(frame_id),
    player_id           INTEGER NOT NULL REFERENCES players(player_id),
    court_x             REAL    NOT NULL,   -- homography-projected court feet
    court_y             REAL    NOT NULL,
    identity_confidence REAL    NOT NULL,
    identity_method     TEXT    NOT NULL    -- ocr / color_cluster / track_propagation
);

CREATE INDEX IF NOT EXISTS idx_vpp_frame   ON video_player_positions(frame_id);
CREATE INDEX IF NOT EXISTS idx_vpp_player  ON video_player_positions(player_id);

-- =============================================================================
-- USEFUL VIEWS
-- =============================================================================

-- Views are recreated on every init_db so column changes propagate.
DROP VIEW IF EXISTS v_current_rosters;
DROP VIEW IF EXISTS v_player_synergy_summary;
DROP VIEW IF EXISTS v_reliable_lineups;

-- Active roster with player details joined
CREATE VIEW IF NOT EXISTS v_current_rosters AS
SELECT
    r.season,
    t.abbreviation  AS team,
    t.full_name     AS team_name,
    p.player_id,
    p.first_name || ' ' || p.last_name AS full_name,
    p.position,
    r.jersey_number
FROM rosters r
JOIN teams   t ON t.team_id   = r.team_id
JOIN players p ON p.player_id = r.player_id
WHERE r.end_date IS NULL;

-- Player synergy summary — pivot-ready for ML feature assembly
CREATE VIEW IF NOT EXISTS v_player_synergy_summary AS
SELECT
    s.player_id,
    p.first_name || ' ' || p.last_name AS full_name,
    s.season,
    MAX(CASE WHEN s.play_type = 'PRBallHandler' THEN s.ppp END) AS pnr_ball_handler_ppp,
    MAX(CASE WHEN s.play_type = 'PRRollMan'     THEN s.ppp END) AS pnr_roll_man_ppp,
    MAX(CASE WHEN s.play_type = 'Isolation'        THEN s.ppp END) AS isolation_ppp,
    MAX(CASE WHEN s.play_type = 'Spotup'           THEN s.ppp END) AS spotup_ppp,
    MAX(CASE WHEN s.play_type = 'Transition'       THEN s.ppp END) AS transition_ppp,
    MAX(CASE WHEN s.play_type = 'Handoff'          THEN s.ppp END) AS handoff_ppp,
    MAX(CASE WHEN s.play_type = 'Cut'              THEN s.ppp END) AS cut_ppp,
    MAX(CASE WHEN s.play_type = 'Postup'           THEN s.ppp END) AS postup_ppp
FROM synergy_play_types s
JOIN players p ON p.player_id = s.player_id
WHERE s.type_grouping = 'offensive'
GROUP BY s.player_id, s.season;

-- Lineup performance with min filter (20+ mins = reliable sample)
CREATE VIEW IF NOT EXISTS v_reliable_lineups AS
SELECT
    lineup_key,
    season,
    player_ids,
    gp,
    min,
    off_rating,
    def_rating,
    net_rating,
    pace
FROM lineup_stats
WHERE min >= 20;
