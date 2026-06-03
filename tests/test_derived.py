"""
tests/test_derived.py — Tests for the lineup + possession derivers.

Covers:
  - identify_starters: first-5-distinct rule
  - derive_team_period_stints: no-sub, single sub, grouped subs, period close
  - derive_game_stints: multi-period carryover
  - derive_game_possessions: made FG, def reb, off reb, TO, FT, and-1, period end
  - attach_lineup_keys: clock window matching against game_lineups
  - End-to-end on synthetic PBP through the DB layer
"""

import json
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from db.database import (
    get_connection, init_db,
    upsert_team, upsert_player, upsert_game, insert_pbp_rows,
    replace_game_lineups, replace_possession_events,
)
from ingestion.derive_lineups import (
    identify_starters,
    derive_team_period_stints,
    derive_game_stints,
    derive_for_game as derive_lineups_for_game,
    backfill_possession_lineups,
)
from ingestion.derive_possessions import (
    _classify_play_type,
    _is_last_ft,
    derive_game_possessions,
    attach_lineup_keys,
    derive_for_game as derive_possessions_for_game,
)
from ingestion.utils import make_lineup_key


HOME = 1610612741   # Bulls (arbitrary)
AWAY = 1610612747   # Lakers
HOME_STARTERS = [101, 102, 103, 104, 105]
AWAY_STARTERS = [201, 202, 203, 204, 205]
HOME_BENCH = [106, 107]
AWAY_BENCH = [206, 207]


# ---------------------------------------------------------------------------
# Synthetic event helpers
# ---------------------------------------------------------------------------

def ev(event_id, period, clock_s, action, *,
       team=None, p1=None, p2=None,
       sub_type=None, qualifiers=None, shot_result=None) -> dict:
    return {
        "event_id":      event_id,
        "period":        period,
        "clock_seconds": clock_s,
        "action_type":   action,
        "sub_type":      sub_type,
        "qualifiers":    json.dumps(qualifiers) if qualifiers is not None else None,
        "player1_id":    p1,
        "player2_id":    p2,
        "team_id":       team,
        "shot_result":   shot_result,
    }


def appearances_for(starters, team, base_event_id, period, clock_s):
    """5 throwaway events that put each starter on the floor for `team`."""
    return [
        ev(base_event_id + i, period, clock_s - i * 0.5, "rebound",
           team=team, p1=pid)
        for i, pid in enumerate(starters)
    ]


def make_test_db():
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    db_path = pathlib.Path(tmp.name)
    init_db(db_path)
    conn = get_connection(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    return db_path, conn


def seed_minimal(conn, game_id="0022300001"):
    for tid, abbr, name in ((HOME, "CHI", "Chicago Bulls"),
                            (AWAY, "LAL", "Los Angeles Lakers")):
        upsert_team(conn, {
            "team_id": tid, "abbreviation": abbr, "full_name": name,
            "conference": "East", "division": "Central",
        })
    # play_by_play.player1_id/player2_id are FKs to players(player_id) — every
    # synthetic ID used in the fixtures must exist before insert.
    for pid in (*HOME_STARTERS, *HOME_BENCH, *AWAY_STARTERS, *AWAY_BENCH):
        upsert_player(conn, {
            "player_id": pid,
            "first_name": f"Test",
            "last_name":  f"Player{pid}",
            "is_active":  1,
            "height_in":  78,
            "weight_lb":  200,
            "position":   "G",
        })
    upsert_game(conn, {
        "game_id": game_id, "season": "2023-24",
        "game_date": "2024-02-01",
        "home_team_id": HOME, "away_team_id": AWAY,
        "home_score": 100, "away_score": 99,
        "has_tracking": 0, "has_video": 0,
    })


# ---------------------------------------------------------------------------
# Lineup deriver
# ---------------------------------------------------------------------------

class TestIdentifyStarters(unittest.TestCase):
    def test_first_five_distinct(self):
        events = [
            ev(1, 1, 720.0, "rebound", team=HOME, p1=101),
            ev(2, 1, 719.5, "2pt", team=HOME, p1=102, shot_result="Missed"),
            ev(3, 1, 719.0, "rebound", team=HOME, p1=103),
            ev(4, 1, 718.5, "2pt", team=HOME, p1=104, p2=105, shot_result="Made"),
            ev(5, 1, 718.0, "rebound", team=HOME, p1=101),  # duplicate, should not re-add
        ]
        starters = identify_starters(events, HOME)
        self.assertEqual(starters, {101, 102, 103, 104, 105})

    def test_skips_substitutions(self):
        events = [
            ev(1, 1, 720.0, "substitution", team=HOME, p1=999),  # ignored
            ev(2, 1, 719.0, "2pt", team=HOME, p1=101, shot_result="Missed"),
            ev(3, 1, 718.0, "rebound", team=HOME, p1=102),
            ev(4, 1, 717.0, "rebound", team=HOME, p1=103),
            ev(5, 1, 716.0, "rebound", team=HOME, p1=104),
            ev(6, 1, 715.0, "rebound", team=HOME, p1=105),
        ]
        starters = identify_starters(events, HOME)
        self.assertEqual(starters, {101, 102, 103, 104, 105})

    def test_other_team_ignored(self):
        events = [
            ev(1, 1, 720.0, "rebound", team=AWAY, p1=999),
            ev(2, 1, 719.0, "rebound", team=HOME, p1=101),
            ev(3, 1, 718.0, "rebound", team=HOME, p1=102),
            ev(4, 1, 717.0, "rebound", team=HOME, p1=103),
            ev(5, 1, 716.0, "rebound", team=HOME, p1=104),
            ev(6, 1, 715.0, "rebound", team=HOME, p1=105),
        ]
        starters = identify_starters(events, HOME)
        self.assertEqual(starters, {101, 102, 103, 104, 105})


class TestDeriveTeamPeriodStints(unittest.TestCase):
    def test_no_subs_one_stint(self):
        events = appearances_for(HOME_STARTERS, HOME, 1, 1, 700.0)
        stints, end = derive_team_period_stints(events, HOME, 1, set(HOME_STARTERS))
        self.assertEqual(len(stints), 1)
        self.assertEqual(stints[0]["start_clock_s"], 720.0)
        self.assertEqual(stints[0]["end_clock_s"], 0.0)
        self.assertEqual(stints[0]["lineup_key"], make_lineup_key(HOME_STARTERS))
        self.assertEqual(end, set(HOME_STARTERS))

    def test_one_sub_two_stints(self):
        # At clock=600, sub out 105, sub in 106. Then a 2pt at clock=400.
        events = [
            ev(10, 1, 600.0, "substitution", team=HOME, p1=105),  # 105 leaves
            ev(11, 1, 600.0, "substitution", team=HOME, p1=106),  # 106 enters
            ev(12, 1, 400.0, "2pt",          team=HOME, p1=101, shot_result="Made"),
        ]
        stints, end = derive_team_period_stints(events, HOME, 1, set(HOME_STARTERS))
        self.assertEqual(len(stints), 2)
        self.assertEqual(stints[0]["start_clock_s"], 720.0)
        self.assertEqual(stints[0]["end_clock_s"], 600.0)
        self.assertEqual(stints[1]["start_clock_s"], 600.0)
        self.assertEqual(stints[1]["end_clock_s"], 0.0)
        self.assertEqual(end, {101, 102, 103, 104, 106})

    def test_grouped_subs_no_zero_length(self):
        # Triple sub at the same clock: no zero-length stint produced.
        events = [
            ev(20, 1, 500.0, "substitution", team=HOME, p1=103),
            ev(21, 1, 500.0, "substitution", team=HOME, p1=104),
            ev(22, 1, 500.0, "substitution", team=HOME, p1=106),
            ev(23, 1, 500.0, "substitution", team=HOME, p1=107),
        ]
        # 103, 104 toggle out; 106, 107 toggle in
        stints, end = derive_team_period_stints(events, HOME, 1, set(HOME_STARTERS))
        self.assertEqual(len(stints), 2)
        for s in stints:
            self.assertGreater(s["start_clock_s"], s["end_clock_s"])
        self.assertEqual(end, {101, 102, 105, 106, 107})

    def test_overtime_period_length(self):
        events = []  # no events; just verify period_length wiring via final stint
        stints, _ = derive_team_period_stints(events, HOME, 5, set(HOME_STARTERS))
        self.assertEqual(stints[0]["start_clock_s"], 300.0)


class TestDeriveGameStints(unittest.TestCase):
    def test_multi_period_carryover(self):
        # Period 1: starters appear, no subs. Period 2: same lineup (carry over).
        events = (
            appearances_for(HOME_STARTERS, HOME, 1, 1, 700.0)
            + appearances_for(AWAY_STARTERS, AWAY, 6, 1, 700.0)
            + appearances_for(HOME_STARTERS, HOME, 100, 2, 700.0)
            + appearances_for(AWAY_STARTERS, AWAY, 200, 2, 700.0)
        )
        stints = derive_game_stints(events, HOME, AWAY)
        # 2 periods × 2 teams × 1 stint each = 4
        self.assertEqual(len(stints), 4)
        periods = sorted({s["period"] for s in stints})
        self.assertEqual(periods, [1, 2])

    def test_skips_period_with_too_few_starters(self):
        # Only 3 distinct players appear for HOME — that period drops out.
        events = [
            ev(1, 1, 720.0, "rebound", team=HOME, p1=101),
            ev(2, 1, 719.0, "rebound", team=HOME, p1=102),
            ev(3, 1, 718.0, "rebound", team=HOME, p1=103),
        ] + appearances_for(AWAY_STARTERS, AWAY, 10, 1, 700.0)
        stints = derive_game_stints(events, HOME, AWAY)
        # AWAY produces 1 stint, HOME none.
        self.assertEqual(len(stints), 1)
        self.assertEqual(stints[0]["team_id"], AWAY)


# ---------------------------------------------------------------------------
# Possession deriver — pure logic
# ---------------------------------------------------------------------------

class TestPlayTypeClassifier(unittest.TestCase):
    def test_qualifier_match(self):
        self.assertEqual(_classify_play_type(json.dumps(["fastbreak"]), None), "Transition")
        self.assertEqual(_classify_play_type(json.dumps(["pickandroll", "pointsinthepaint"]), None), "PRBallHandler")

    def test_sub_type_fallback(self):
        self.assertEqual(_classify_play_type(None, "Hook Shot"), "Postup")
        self.assertEqual(_classify_play_type(None, "Driving Layup"), "PRBallHandler")

    def test_no_match_returns_none(self):
        self.assertIsNone(_classify_play_type(json.dumps([]), None))
        self.assertIsNone(_classify_play_type(json.dumps(["pointsinthepaint"]), None))


class TestIsLastFt(unittest.TestCase):
    def test_x_of_x(self):
        self.assertTrue(_is_last_ft("Free Throw 2 of 2"))
        self.assertTrue(_is_last_ft("Free Throw 1 of 1"))
        self.assertTrue(_is_last_ft("Free Throw 3 of 3"))

    def test_not_last(self):
        self.assertFalse(_is_last_ft("Free Throw 1 of 2"))
        self.assertFalse(_is_last_ft("Free Throw 2 of 3"))

    def test_technical(self):
        self.assertTrue(_is_last_ft("Free Throw Technical"))

    def test_missing_defaults_true(self):
        self.assertTrue(_is_last_ft(None))
        self.assertTrue(_is_last_ft(""))


class TestDeriveGamePossessions(unittest.TestCase):
    def test_made_fg_terminates(self):
        events = [
            ev(1, 1, 700.0, "2pt", team=HOME, p1=101, shot_result="Made"),
        ]
        out = derive_game_possessions(events, HOME, AWAY)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["outcome"], "made_2")
        self.assertEqual(out[0]["points"], 2)
        self.assertEqual(out[0]["offense_team_id"], HOME)
        self.assertEqual(out[0]["defense_team_id"], AWAY)

    def test_made_three_terminates(self):
        events = [
            ev(1, 1, 700.0, "3pt", team=HOME, p1=101, shot_result="Made"),
        ]
        out = derive_game_possessions(events, HOME, AWAY)
        self.assertEqual(out[0]["outcome"], "made_3")
        self.assertEqual(out[0]["points"], 3)

    def test_missed_then_def_rebound(self):
        events = [
            ev(1, 1, 700.0, "2pt",     team=HOME, p1=101, shot_result="Missed"),
            ev(2, 1, 698.0, "rebound", team=AWAY, p1=201),
        ]
        out = derive_game_possessions(events, HOME, AWAY)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["outcome"], "missed")
        self.assertEqual(out[0]["points"], 0)
        self.assertEqual(out[0]["offense_team_id"], HOME)

    def test_offensive_rebound_continues(self):
        events = [
            ev(1, 1, 700.0, "2pt",     team=HOME, p1=101, shot_result="Missed"),
            ev(2, 1, 698.0, "rebound", team=HOME, p1=102),
            ev(3, 1, 695.0, "2pt",     team=HOME, p1=102, shot_result="Made"),
        ]
        out = derive_game_possessions(events, HOME, AWAY)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["outcome"], "made_2")
        self.assertEqual(out[0]["points"], 2)
        # Possession spans from the missed shot to the made putback.
        self.assertEqual(out[0]["start_clock_s"], 700.0)
        self.assertEqual(out[0]["end_clock_s"], 695.0)

    def test_turnover(self):
        events = [
            ev(1, 1, 700.0, "turnover", team=HOME, p1=101),
        ]
        out = derive_game_possessions(events, HOME, AWAY)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["outcome"], "turnover")
        self.assertEqual(out[0]["points"], 0)

    def test_and_one_folds_into_one_possession(self):
        # Made 2pt, then foul, then made 1-of-1 FT — should be 3 points, one possession.
        events = [
            ev(1, 1, 700.0, "2pt",       team=HOME, p1=101, shot_result="Made"),
            ev(2, 1, 700.0, "foul",      team=AWAY, p1=201),
            ev(3, 1, 699.0, "freethrow", team=HOME, p1=101,
               sub_type="Free Throw 1 of 1", shot_result="Made"),
        ]
        out = derive_game_possessions(events, HOME, AWAY)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["points"], 3)
        # And-1 outcome lumped into made_3 since pts >= 3.
        self.assertEqual(out[0]["outcome"], "made_3")

    def test_two_shot_foul_made_both(self):
        # Foul + 2 FTs, both made. Single possession, 2 points.
        events = [
            ev(1, 1, 700.0, "foul",      team=AWAY, p1=201),
            ev(2, 1, 699.0, "freethrow", team=HOME, p1=101,
               sub_type="Free Throw 1 of 2", shot_result="Made"),
            ev(3, 1, 698.0, "freethrow", team=HOME, p1=101,
               sub_type="Free Throw 2 of 2", shot_result="Made"),
        ]
        out = derive_game_possessions(events, HOME, AWAY)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["points"], 2)
        self.assertEqual(out[0]["outcome"], "made_2")

    def test_period_end_closes(self):
        events = [
            ev(1, 1, 30.0, "2pt",    team=HOME, p1=101, shot_result="Missed"),
            ev(2, 1, 0.0,  "period", team=None, p1=None),
        ]
        out = derive_game_possessions(events, HOME, AWAY)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["outcome"], "period_end")

    def test_alternating_possessions(self):
        # Made FG → opponent's possession → made FG.
        events = [
            ev(1, 1, 700.0, "2pt", team=HOME, p1=101, shot_result="Made"),
            ev(2, 1, 690.0, "3pt", team=AWAY, p1=201, shot_result="Made"),
        ]
        out = derive_game_possessions(events, HOME, AWAY)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["offense_team_id"], HOME)
        self.assertEqual(out[1]["offense_team_id"], AWAY)
        self.assertEqual(out[1]["outcome"], "made_3")


# ---------------------------------------------------------------------------
# Lineup attachment + end-to-end through the DB
# ---------------------------------------------------------------------------

class TestEndToEnd(unittest.TestCase):
    def setUp(self):
        self.db_path, self.conn = make_test_db()
        self.game_id = "0022300001"
        seed_minimal(self.conn, self.game_id)

    def tearDown(self):
        self.conn.close()

    def _insert_pbp(self, events):
        rows = []
        for e in events:
            rows.append({
                "game_id":      self.game_id,
                "event_id":     e["event_id"],
                "period":       e["period"],
                "clock":        None,
                "clock_seconds": e["clock_seconds"],
                "action_type":  e["action_type"],
                "sub_type":     e.get("sub_type"),
                "qualifiers":   e.get("qualifiers") or "[]",
                "player1_id":   e.get("player1_id"),
                "player2_id":   e.get("player2_id"),
                "team_id":      e.get("team_id"),
                "shot_result":  e.get("shot_result"),
                "x_legacy":     None,
                "y_legacy":     None,
                "score_home":   None,
                "score_away":   None,
            })
        insert_pbp_rows(self.conn, rows)
        self.conn.commit()

    def _build_full_period(self):
        """A short, fully-formed period: starters established, one sub, a few possessions."""
        events = []
        eid = 1
        # Period 1 — establish starters via a flurry of inconsequential events.
        for pid in HOME_STARTERS:
            events.append(ev(eid, 1, 720.0 - eid * 0.1, "rebound", team=HOME, p1=pid))
            eid += 1
        for pid in AWAY_STARTERS:
            events.append(ev(eid, 1, 715.0 - eid * 0.1, "rebound", team=AWAY, p1=pid))
            eid += 1
        # HOME makes a 2.
        events.append(ev(eid, 1, 700.0, "2pt", team=HOME, p1=101, shot_result="Made")); eid += 1
        # AWAY misses, HOME def reb, then HOME makes a 3.
        events.append(ev(eid, 1, 690.0, "3pt", team=AWAY, p1=201, shot_result="Missed")); eid += 1
        events.append(ev(eid, 1, 688.0, "rebound", team=HOME, p1=102)); eid += 1
        events.append(ev(eid, 1, 680.0, "3pt", team=HOME, p1=103, shot_result="Made")); eid += 1
        # Sub at 600: HOME bring 106 in for 105.
        events.append(ev(eid, 1, 600.0, "substitution", team=HOME, p1=105)); eid += 1
        events.append(ev(eid, 1, 600.0, "substitution", team=HOME, p1=106)); eid += 1
        # AWAY turnover.
        events.append(ev(eid, 1, 580.0, "turnover", team=AWAY, p1=202)); eid += 1
        # HOME makes a 2 (after sub — should attach to the new lineup).
        events.append(ev(eid, 1, 570.0, "2pt", team=HOME, p1=106, shot_result="Made")); eid += 1
        # End of period.
        events.append(ev(eid, 1, 0.0, "period", team=None, p1=None)); eid += 1
        return events

    def test_lineup_attachment_picks_correct_stint(self):
        events = self._build_full_period()
        self._insert_pbp(events)

        lineups_written = derive_lineups_for_game(self.conn, self.game_id)
        self.conn.commit()
        self.assertGreater(lineups_written, 0)

        possessions_written = derive_possessions_for_game(self.conn, self.game_id)
        self.conn.commit()
        self.assertGreater(possessions_written, 0)

        rows = self.conn.execute(
            "SELECT start_clock_s, offense_team_id, offense_lineup_key, defense_lineup_key, points "
            "FROM possession_events WHERE game_id = ? ORDER BY period ASC, start_clock_s DESC",
            (self.game_id,),
        ).fetchall()

        # Every possession should have both lineup keys attached.
        for r in rows:
            self.assertIsNotNone(r["offense_lineup_key"], f"missing offense at {r['start_clock_s']}")
            self.assertIsNotNone(r["defense_lineup_key"], f"missing defense at {r['start_clock_s']}")

        # Possession after the sub (start_clock_s <= 600) should reflect the new lineup with 106 in.
        post_sub = [r for r in rows
                    if r["offense_team_id"] == HOME and r["start_clock_s"] <= 600.0]
        self.assertTrue(post_sub, "expected at least one HOME possession after the sub")
        post_sub_key = post_sub[0]["offense_lineup_key"]
        self.assertIn("106", post_sub_key)
        self.assertNotIn("105", post_sub_key.split("-"))

    def test_re_running_is_idempotent(self):
        events = self._build_full_period()
        self._insert_pbp(events)

        derive_lineups_for_game(self.conn, self.game_id)
        derive_possessions_for_game(self.conn, self.game_id)
        self.conn.commit()
        first_lineups = self.conn.execute(
            "SELECT COUNT(*) FROM game_lineups WHERE game_id = ?", (self.game_id,),
        ).fetchone()[0]
        first_poss = self.conn.execute(
            "SELECT COUNT(*) FROM possession_events WHERE game_id = ?", (self.game_id,),
        ).fetchone()[0]

        # Second run replaces, doesn't accumulate.
        derive_lineups_for_game(self.conn, self.game_id)
        derive_possessions_for_game(self.conn, self.game_id)
        self.conn.commit()
        second_lineups = self.conn.execute(
            "SELECT COUNT(*) FROM game_lineups WHERE game_id = ?", (self.game_id,),
        ).fetchone()[0]
        second_poss = self.conn.execute(
            "SELECT COUNT(*) FROM possession_events WHERE game_id = ?", (self.game_id,),
        ).fetchone()[0]

        self.assertEqual(first_lineups, second_lineups)
        self.assertEqual(first_poss, second_poss)


# ---------------------------------------------------------------------------
# pbpstats precedence + lineup back-fill
# ---------------------------------------------------------------------------

class TestPbpstatsPrecedence(unittest.TestCase):
    def setUp(self):
        self.db_path, self.conn = make_test_db()
        self.game_id = "0022300100"
        seed_minimal(self.conn, self.game_id)

    def tearDown(self):
        self.conn.close()

    def test_skips_when_pbpstats_present(self):
        # Pre-seed a pbpstats-sourced possession.
        replace_possession_events(self.conn, self.game_id, [{
            "game_id": self.game_id,
            "offense_team_id": HOME, "defense_team_id": AWAY,
            "period": 1, "start_clock_s": 720.0, "end_clock_s": 700.0,
            "offense_lineup_key": None, "defense_lineup_key": None,
            "play_type": None, "play_type_source": "pbpstats",
            "outcome": "made_2", "points": 2, "terminal_event_id": None,
            "start_type": "Off Steal", "video_url": "https://x/1.mp4",
        }])
        self.conn.commit()

        result = derive_possessions_for_game(self.conn, self.game_id)
        self.assertEqual(result, 0)
        # The pbpstats row is still there.
        n = self.conn.execute(
            "SELECT COUNT(*) FROM possession_events WHERE game_id = ? AND play_type_source = 'pbpstats'",
            (self.game_id,),
        ).fetchone()[0]
        self.assertEqual(n, 1)

    def test_runs_when_no_pbpstats(self):
        # Seed PBP with a single made shot so the heuristic deriver has work.
        rows = []
        for i, pid in enumerate(HOME_STARTERS):
            rows.append({
                "game_id": self.game_id, "event_id": i + 1, "period": 1,
                "clock": None, "clock_seconds": 720.0 - i * 0.1,
                "action_type": "rebound", "sub_type": None, "qualifiers": "[]",
                "player1_id": pid, "player2_id": None, "team_id": HOME,
                "shot_result": None, "x_legacy": None, "y_legacy": None,
                "score_home": None, "score_away": None,
            })
        for i, pid in enumerate(AWAY_STARTERS):
            rows.append({
                "game_id": self.game_id, "event_id": i + 10, "period": 1,
                "clock": None, "clock_seconds": 715.0 - i * 0.1,
                "action_type": "rebound", "sub_type": None, "qualifiers": "[]",
                "player1_id": pid, "player2_id": None, "team_id": AWAY,
                "shot_result": None, "x_legacy": None, "y_legacy": None,
                "score_home": None, "score_away": None,
            })
        rows.append({
            "game_id": self.game_id, "event_id": 50, "period": 1,
            "clock": None, "clock_seconds": 700.0,
            "action_type": "2pt", "sub_type": None, "qualifiers": "[]",
            "player1_id": 101, "player2_id": None, "team_id": HOME,
            "shot_result": "Made", "x_legacy": None, "y_legacy": None,
            "score_home": 2, "score_away": 0,
        })
        from db.database import insert_pbp_rows
        insert_pbp_rows(self.conn, rows)
        self.conn.commit()

        result = derive_possessions_for_game(self.conn, self.game_id)
        self.assertGreater(result, 0)
        sources = {r[0] for r in self.conn.execute(
            "SELECT play_type_source FROM possession_events WHERE game_id = ?",
            (self.game_id,),
        ).fetchall()}
        self.assertEqual(sources, {"pbp_inferred"})

    def test_force_overrides_precedence(self):
        # Pre-seed the pbpstats possession.
        replace_possession_events(self.conn, self.game_id, [{
            "game_id": self.game_id,
            "offense_team_id": HOME, "defense_team_id": AWAY,
            "period": 1, "start_clock_s": 720.0, "end_clock_s": 700.0,
            "offense_lineup_key": None, "defense_lineup_key": None,
            "play_type": None, "play_type_source": "pbpstats",
            "outcome": "made_2", "points": 2, "terminal_event_id": None,
            "start_type": "Off Steal", "video_url": "https://x/1.mp4",
        }])
        # Seed PBP so the heuristic deriver has work to do under force=True.
        from db.database import insert_pbp_rows
        rows = []
        eid = 1
        for pid in HOME_STARTERS:
            rows.append({
                "game_id": self.game_id, "event_id": eid, "period": 1,
                "clock": None, "clock_seconds": 720.0 - eid * 0.1,
                "action_type": "rebound", "sub_type": None, "qualifiers": "[]",
                "player1_id": pid, "player2_id": None, "team_id": HOME,
                "shot_result": None, "x_legacy": None, "y_legacy": None,
                "score_home": None, "score_away": None,
            })
            eid += 1
        rows.append({
            "game_id": self.game_id, "event_id": eid, "period": 1,
            "clock": None, "clock_seconds": 700.0,
            "action_type": "2pt", "sub_type": None, "qualifiers": "[]",
            "player1_id": 101, "player2_id": None, "team_id": HOME,
            "shot_result": "Made", "x_legacy": None, "y_legacy": None,
            "score_home": 2, "score_away": 0,
        })
        insert_pbp_rows(self.conn, rows)
        self.conn.commit()

        derive_possessions_for_game(self.conn, self.game_id, force=True)
        sources = {r[0] for r in self.conn.execute(
            "SELECT play_type_source FROM possession_events WHERE game_id = ?",
            (self.game_id,),
        ).fetchall()}
        # pbpstats row replaced by heuristic-derived rows.
        self.assertEqual(sources, {"pbp_inferred"})


class TestLineupBackfill(unittest.TestCase):
    def setUp(self):
        self.db_path, self.conn = make_test_db()
        self.game_id = "0022300101"
        seed_minimal(self.conn, self.game_id)

        # Pre-seed a stint covering period 1 from clock 720 down to 0.
        replace_game_lineups(self.conn, self.game_id, [{
            "game_id": self.game_id, "team_id": HOME, "period": 1,
            "start_clock_s": 720.0, "end_clock_s": 0.0,
            "player_ids": json.dumps(HOME_STARTERS),
            "lineup_key": make_lineup_key(HOME_STARTERS),
        }, {
            "game_id": self.game_id, "team_id": AWAY, "period": 1,
            "start_clock_s": 720.0, "end_clock_s": 0.0,
            "player_ids": json.dumps(AWAY_STARTERS),
            "lineup_key": make_lineup_key(AWAY_STARTERS),
        }])
        # Pre-seed a possession with NULL lineup keys.
        replace_possession_events(self.conn, self.game_id, [{
            "game_id": self.game_id,
            "offense_team_id": HOME, "defense_team_id": AWAY,
            "period": 1, "start_clock_s": 700.0, "end_clock_s": 690.0,
            "offense_lineup_key": None, "defense_lineup_key": None,
            "play_type": None, "play_type_source": "pbpstats",
            "outcome": "made_2", "points": 2, "terminal_event_id": None,
            "start_type": "Off Steal", "video_url": None,
        }])
        self.conn.commit()

    def tearDown(self):
        self.conn.close()

    def test_backfill_fills_both_keys(self):
        n = backfill_possession_lineups(self.conn, self.game_id)
        self.assertEqual(n, 1)
        row = self.conn.execute(
            "SELECT offense_lineup_key, defense_lineup_key FROM possession_events "
            "WHERE game_id = ?", (self.game_id,),
        ).fetchone()
        self.assertEqual(row["offense_lineup_key"], make_lineup_key(HOME_STARTERS))
        self.assertEqual(row["defense_lineup_key"], make_lineup_key(AWAY_STARTERS))

    def test_backfill_leaves_already_filled_rows_alone(self):
        # First run fills the row.
        backfill_possession_lineups(self.conn, self.game_id)
        self.conn.commit()
        # Second run should be a no-op (no rows match the WHERE).
        n = backfill_possession_lineups(self.conn, self.game_id)
        self.assertEqual(n, 0)

    def test_derive_lineups_invokes_backfill(self):
        # Wipe the pre-seeded stints so derive_for_game has to recompute them
        # from PBP, then verify the possession row gets filled.
        self.conn.execute("DELETE FROM game_lineups WHERE game_id = ?", (self.game_id,))
        self.conn.commit()

        # Seed enough PBP to identify starters for both teams in period 1.
        from db.database import insert_pbp_rows
        rows = []
        eid = 1
        for pid in HOME_STARTERS:
            rows.append({
                "game_id": self.game_id, "event_id": eid, "period": 1,
                "clock": None, "clock_seconds": 720.0 - eid * 0.1,
                "action_type": "rebound", "sub_type": None, "qualifiers": "[]",
                "player1_id": pid, "player2_id": None, "team_id": HOME,
                "shot_result": None, "x_legacy": None, "y_legacy": None,
                "score_home": None, "score_away": None,
            })
            eid += 1
        for pid in AWAY_STARTERS:
            rows.append({
                "game_id": self.game_id, "event_id": eid, "period": 1,
                "clock": None, "clock_seconds": 715.0 - eid * 0.1,
                "action_type": "rebound", "sub_type": None, "qualifiers": "[]",
                "player1_id": pid, "player2_id": None, "team_id": AWAY,
                "shot_result": None, "x_legacy": None, "y_legacy": None,
                "score_home": None, "score_away": None,
            })
            eid += 1
        insert_pbp_rows(self.conn, rows)
        self.conn.commit()

        derive_lineups_for_game(self.conn, self.game_id)
        self.conn.commit()

        row = self.conn.execute(
            "SELECT offense_lineup_key, defense_lineup_key FROM possession_events "
            "WHERE game_id = ?", (self.game_id,),
        ).fetchone()
        self.assertIsNotNone(row["offense_lineup_key"])
        self.assertIsNotNone(row["defense_lineup_key"])


if __name__ == "__main__":
    unittest.main()
