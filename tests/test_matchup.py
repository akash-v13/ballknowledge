"""Five attackers against five defenders: the estimate, the ranking, the API and the page's rosters.

The made-up league scores on 40% of possessions at 1.0 points in every job. Players
get their own numbers only where a test needs them, so each expected value can be
worked out by hand.
"""

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api.deps as deps
from api.main import app
from db.database import (
    get_connection, init_db, upsert_lineup_stat, upsert_play, upsert_player, upsert_player_season_stat,
    upsert_synergy_row, upsert_team_play_type,
)
from ingestion.ingest_analytics import combine_teams
from ml import play_probability as pp
from ml.rosters import team_rosters

SEASON, BEFORE = "2026-27", "2025-26"
ATL, BOS = 1610612737, 1610612738
OFFENSE, DEFENSE = [1, 2, 3, 4, 5], [11, 12, 13, 14, 15]


def give(conn, player, job, poss, score, points=None, side="offensive", season=SEASON):
    upsert_synergy_row(conn, {
        "player_id": player, "team_id": ATL if player < 10 else BOS, "season": season, "play_type": job,
        "type_grouping": side, "poss_pg": None, "ppp": points or score * 2.5, "efg_pct": None, "fg_pct": None,
        "tov_pct": None, "percentile": None, "poss": poss, "score_pct": score,
    })


def play(shooters, name="Test", **jobs):
    """A play where role 1 handles the ball, 5 screens, and the rest spot up, unless told otherwise."""
    roles = {"1": "PRBallHandler", "2": "Spotup", "3": "Spotup", "4": "Spotup", "5": "PRRollMan"}
    roles.update({k[1:]: v for k, v in jobs.items()})
    return {"play_id": name, "name": name, "shooters": shooters,
            "role_actions": {r: {"primary_action": a} for r, a in roles.items()}}


@pytest.fixture
def conn(tmp_path):
    path = tmp_path / "test.db"
    init_db(path)
    c = get_connection(path)
    for i, p in enumerate(OFFENSE + DEFENSE):
        upsert_player(c, {"player_id": p, "first_name": "Player", "last_name": str(p), "is_active": 1,
                          "height_in": None, "weight_lb": None, "position": "GGFFC"[i % 5]})
        c.execute("INSERT INTO rosters (player_id, team_id, season) VALUES (?, ?, ?)",
                  (p, ATL if p < 10 else BOS, SEASON))
    for team in (ATL, BOS):
        for job in pp.HALF_COURT:
            upsert_team_play_type(c, {"team_id": team, "season": SEASON, "play_type": job,
                                      "poss": 1000, "ppp": 1.0, "score_pct": 0.4})
    c.commit()
    yield c
    c.close()


# -- the estimate ------------------------------------------------------------

def test_an_average_player_makes_an_average_play(conn):
    give(conn, 1, "PRBallHandler", 500, 0.4)
    e = pp.Matchup(conn, SEASON, OFFENSE).rate(play([1]))
    assert e.success == pytest.approx(0.4) and e.points == pytest.approx(1.0)


def test_a_few_good_possessions_count_for_less_than_many(conn):
    give(conn, 1, "PRBallHandler", 150, 0.6)
    m = pp.Matchup(conn, SEASON, OFFENSE)
    assert m.skill(0, "PRBallHandler").score == pytest.approx(0.5)      # halfway, at 150 possessions
    give(conn, 1, "PRBallHandler", 15000, 0.6)
    assert pp.Matchup(conn, SEASON, OFFENSE).skill(0, "PRBallHandler").score == pytest.approx(0.598, abs=0.001)


def test_last_season_counts_half(conn):
    give(conn, 1, "PRBallHandler", 300, 0.6, season=BEFORE)
    s = pp.Matchup(conn, SEASON, OFFENSE).skill(0, "PRBallHandler")
    assert s.score == pytest.approx(0.5)            # 300 at half weight, like 150 this season
    assert s.possessions == 300                     # but we report what was really counted


def test_efficient_jobs_do_not_win_by_themselves(conn):
    """Cuts score far more often than pick and rolls, because only cuts that got the
    ball are counted. An average cutter must not beat a good ball handler."""
    for team in (ATL, BOS):
        upsert_team_play_type(conn, {"team_id": team, "season": SEASON, "play_type": "Cut",
                                     "poss": 1000, "ppp": 1.3, "score_pct": 0.65})
    give(conn, 1, "PRBallHandler", 1000, 0.48)
    give(conn, 2, "Cut", 1000, 0.65)
    rated, _ = pp.Matchup(conn, SEASON, OFFENSE).rank([play([2], "cut", r2="Cut"), play([1], "roll")])
    assert [g.plays[0]["name"] for g in rated] == ["roll", "cut"]


def test_better_defenders_lower_the_chance_but_only_a_little(conn):
    give(conn, 1, "PRBallHandler", 1000, 0.45)
    alone = pp.Matchup(conn, SEASON, OFFENSE).rate(play([1])).success
    give(conn, 11, "PRBallHandler", 200, 0.2, side="defensive")
    m = pp.Matchup(conn, SEASON, OFFENSE, DEFENSE)
    # 200 possessions at 20%, with 800 average ones mixed in, is 36% allowed instead of 40%.
    assert m.skill(0, "PRBallHandler").defender_edge == pytest.approx(-0.04, abs=0.003)
    assert alone - 0.05 < m.rate(play([1])).success < alone


def test_a_defender_with_no_numbers_takes_half_his_teams_edge(conn):
    upsert_team_play_type(conn, {"team_id": BOS, "season": SEASON, "play_type": "Cut",
                                 "poss": 1000, "ppp": 0.8, "score_pct": 0.3})
    m = pp.Matchup(conn, SEASON, OFFENSE, DEFENSE)
    league = (0.4 + 0.3) / 2
    assert m._allowed(11, "Cut")[0] == pytest.approx((league + 0.3) / 2)


def test_the_defender_follows_the_player_not_the_role(conn):
    give(conn, 2, "PRBallHandler", 1000, 0.5)
    give(conn, 12, "PRBallHandler", 1000, 0.2, side="defensive")
    m = pp.Matchup(conn, SEASON, OFFENSE, DEFENSE)
    e = m.rate(play([1]))
    assert e.options[0].spot == 1 and e.options[0].skill.defender_edge < -0.05


# -- who plays which role ----------------------------------------------------

def test_wings_trade_roles_with_wings_and_bigs_with_bigs(conn):
    give(conn, 3, "PRBallHandler", 500, 0.5)
    give(conn, 5, "PRBallHandler", 500, 0.9)        # not a playmaker, so he stays inside
    m = pp.Matchup(conn, SEASON, OFFENSE)
    assert m.rate(play([1])).assignment[0] == 2
    assert m.rate(play([1]), swap=False).success is None


def test_a_job_goes_to_someone_who_really_does_it(conn):
    """25 lucky pick and rolls must not beat 279 real ones."""
    give(conn, 1, "PRBallHandler", 279, 0.41)
    give(conn, 3, "PRBallHandler", 25, 0.6)
    m = pp.Matchup(conn, SEASON, OFFENSE)
    assert m.skill(2, "PRBallHandler").score > m.skill(0, "PRBallHandler").score
    assert m.rate(play([1])).options[0].spot == 0


def passes(conn, player, potential_ast, minutes=1500):
    """Season stats: how often a player sets up a shot."""
    upsert_player_season_stat(conn, {
        "player_id": player, "team_id": ATL, "season": SEASON, "gp": 40, "pts_pg": None, "reb_pg": None, "ast_pg": None,
        "fg_pct": None, "fg3_pct": None, "ts_pct": None, "usg_pct": None, "def_rating": None,
        "minutes": minutes, "potential_ast": potential_ast})


@pytest.fixture
def warriors(conn):
    """Spot 1 is Curry: shoots a lot, great off a handoff. Spot 4 is Green: finishes few
    pick and rolls but sets up more shots than anyone. Everyone else is ordinary."""
    give(conn, 1, "PRBallHandler", 279, 0.41)
    give(conn, 1, "Spotup", 700, 0.45)
    give(conn, 4, "PRBallHandler", 25, 0.44)
    give(conn, 4, "PRRollMan", 85, 0.5)
    give(conn, 4, "Spotup", 200, 0.35)
    for p in (2, 3, 5):
        give(conn, p, "Spotup", 500, 0.4)
        give(conn, p, "PRRollMan", 60, 0.5)
    for p, potential in ((1, 380), (2, 200), (3, 200), (4, 570), (5, 100)):
        passes(conn, p, potential)
    return pp.Matchup(conn, SEASON, OFFENSE)


def test_a_playmaking_big_can_run_the_play(warriors):
    """Play-type numbers count who finished, so they miss a player who runs the
    offence and passes. Passes that led to a shot show him."""
    assert warriors.playmaking[3] > pp.PLAYMAKER > warriors.playmaking[4]
    e = warriors.rate({**play([2]), "ball": 1})
    assert e.assignment[0] == 3                       # Green starts with the ball
    assert e.options[0].spot == 0                     # and Curry gets the shot
    assert sorted(e.assignment) == [0, 1, 2, 3, 4]


def test_a_passer_leaves_more_for_the_next_option(warriors):
    first = {s: warriors._try(play([1, 2]), a)[0].options for s, a in ((0, (0, 1, 2, 3, 4)), (3, (3, 0, 1, 2, 4)))}
    curry, green = first[0], first[3]
    assert green[0].share < 0.4 < 0.5 < curry[0].share
    assert green[1].share > curry[1].share


def test_you_can_choose_who_starts_with_the_ball(warriors):
    for role in range(1, 6):
        p = {**play([2]), "ball": role}
        for spot in range(5):
            assert warriors.rate(p, starter=spot).assignment[role - 1] == spot


def test_without_passing_numbers_everyone_is_average(conn):
    m = pp.Matchup(conn, SEASON, OFFENSE)
    assert m.finishing == [1.0] * 5 and max(m.playmaking) < pp.PLAYMAKER


# -- no data -----------------------------------------------------------------

def test_no_data_is_none_and_never_a_number(conn):
    give(conn, 1, "PRBallHandler", 500, 0.5)
    m = pp.Matchup(conn, SEASON, OFFENSE)
    e = m.rate(play([1], r1="Postup"))
    assert e.success is None and e.points is None
    rated, not_rated = m.rank([play([1], "ok"), play([1], "no", r1="Postup")])
    assert [g.plays[0]["name"] for g in rated] == ["ok"]
    assert [g.plays[0]["name"] for g in not_rated] == ["no"]


def test_a_missing_second_option_is_marked_and_the_play_still_rated(conn):
    give(conn, 1, "PRBallHandler", 500, 0.5)
    e = pp.Matchup(conn, SEASON, OFFENSE).rate(play([1, 5]))
    assert e.success > 0.4 and e.options[1].skill is None


def test_a_season_without_stats_raises(conn):
    with pytest.raises(pp.NoStats):
        pp.Matchup(conn, "2019-20", OFFENSE)


def test_rows_from_before_possessions_were_stored_are_not_used(conn):
    """An old database has points per possession but no counts. Without a count there
    is no telling 6 possessions from 600."""
    give(conn, 1, "PRBallHandler", None, None, points=1.4)
    assert pp.Matchup(conn, SEASON, OFFENSE).skill(0, "PRBallHandler") is None


# -- ranking -----------------------------------------------------------------

def test_plays_with_the_same_options_are_one_entry(conn):
    give(conn, 1, "PRBallHandler", 500, 0.5)
    rated, _ = pp.Matchup(conn, SEASON, OFFENSE).rank([play([1], "a"), play([1], "b")])
    assert [[p["name"] for p in g.plays] for g in rated] == [["a", "b"]]


def test_ranking_by_points_can_differ_from_ranking_by_chance(conn):
    give(conn, 1, "PRBallHandler", 1000, 0.50, points=1.00)
    give(conn, 2, "Spotup", 1000, 0.42, points=1.25)       # fewer makes, but threes
    m = pp.Matchup(conn, SEASON, OFFENSE)
    plays = [play([1], "drive"), play([2], "three")]
    assert m.rank(plays)[0][0].plays[0]["name"] == "drive"
    assert m.rank(plays, by="points")[0][0].plays[0]["name"] == "three"


# -- the API -----------------------------------------------------------------

@pytest.fixture
def client(conn, monkeypatch):
    path = conn.execute("PRAGMA database_list").fetchone()["file"]
    monkeypatch.setattr(deps, "get_connection", lambda: get_connection(path))
    give(conn, 1, "PRBallHandler", 500, 0.5)
    for p in (play([1], "good"), play([1], "unknown", r1="Postup")):
        upsert_play(conn, {**p, "family": "HC", "team": "ATL", "season": "2018-19", "source_page": 7, "description": None,
                           "role_actions": json.dumps(p["role_actions"]), "shooters": json.dumps(p["shooters"]), "frames": "[]"})
    conn.commit()
    return TestClient(app)


def ask(client, path="/plays/rank", **changes):
    return client.post(path, json={"season": SEASON, "offense_ids": OFFENSE, "defense_ids": DEFENSE, **changes})


def test_rank_returns_rated_and_unrated_plays(client):
    body = ask(client).json()
    assert body["average_success"] == pytest.approx(0.4)
    assert body["groups"][0]["plays"][0]["name"] == "good" and body["groups"][0]["success"] > 0.4
    assert body["not_rated"][0]["success"] is None and body["not_rated"][0]["options"][0]["score"] is None


def test_one_play_agrees_with_the_ranking_and_says_who_plays_where(client):
    one = ask(client, "/plays/good/probability").json()
    assert one["success"] == ask(client).json()["groups"][0]["success"]
    assert one["roles"] == {str(i): i for i in OFFENSE}
    assert one["options"][0]["defender_name"] == "Player 11"


def test_defense_is_optional(client):
    option = ask(client, defense_ids=None).json()["groups"][0]["options"][0]
    assert option["defender_name"] is None and option["defender_edge"] is None


@pytest.mark.parametrize("changes, status, message", [
    ({"offense_ids": [1, 2, 3, 4]}, 422, ""),
    ({"defense_ids": [1, 12, 13, 14, 15]}, 422, "picked twice"),
    ({"offense_ids": [1, 2, 3, 4, 99]}, 404, "No such player: 99"),
    ({"starter_id": 11}, 422, "must be on offense"),
    ({"season": "2019-20"}, 404, "ingest_analytics --season 2019-20"),
])
def test_bad_requests_say_what_is_wrong(client, changes, status, message):
    r = ask(client, **changes)
    assert r.status_code == status and message in r.text


def test_unknown_play_is_404(client):
    assert ask(client, "/plays/nope/probability").status_code == 404


# -- rosters and stats -------------------------------------------------------

def test_default_five_is_the_most_used_one_still_together(conn):
    for p, rebounds, assists in ((1, 3, 9), (2, 4, 4), (3, 5, 2), (4, 9, 1), (5, 11, 2)):
        upsert_player_season_stat(conn, {"player_id": p, "team_id": ATL, "season": SEASON, "gp": 9, "pts_pg": 10.0,
                                         "reb_pg": rebounds, "ast_pg": assists, "fg_pct": None, "fg3_pct": None,
                                         "ts_pct": None, "usg_pct": None, "def_rating": None})
    # The five with the most minutes includes someone who now plays for Boston.
    for five, minutes in (([5, 4, 3, 2, 11], 300.0), ([5, 4, 3, 2, 1], 200.0)):
        upsert_lineup_stat(conn, {"lineup_key": str(five), "season": SEASON, "player_ids": json.dumps(five), "gp": 9,
                                  "min": minutes, "off_rating": 1, "def_rating": 1, "net_rating": 0, "pace": 1,
                                  "ts_pct": 1, "ast_pct": 1, "reb_pct": 1, "pie": 1})
    give(conn, 1, "Cut", 50, 0.5, season=BEFORE)
    teams = {t["abbreviation"]: t for t in team_rosters(conn, SEASON)}
    assert teams["ATL"]["five"] == [1, 2, 3, 4, 5]         # guards, then forwards, then the centre
    assert len(teams["BOS"]["five"]) == 5                  # no lineup data: still something to start from
    assert {p["player_id"]: p["has_stats"] for p in teams["ATL"]["players"]} == {1: True, 2: False, 3: False, 4: False, 5: False}
    assert "CHI" not in teams                              # nobody on its roster


def test_a_traded_players_teams_are_added_up():
    """They used to overwrite each other, so only one team's numbers survived."""
    row = {"PLAYER_ID": 7, "PLAYER_NAME": "Seven", "GP": 10, "FG_PCT": 0.5, "EFG_PCT": 0.5, "TOV_POSS_PCT": 0.1,
           "FGA": 50, "PERCENTILE": 0.9}
    both = combine_teams(pd.DataFrame([
        {**row, "TEAM_ID": ATL, "POSS": 100, "PTS": 90, "SCORE_POSS_PCT": 0.4},
        {**row, "TEAM_ID": BOS, "POSS": 300, "PTS": 330, "SCORE_POSS_PCT": 0.6},
    ]))
    assert len(both) == 1
    assert both[0]["poss"] == 400 and both[0]["ppp"] == 1.05 and both[0]["score_pct"] == pytest.approx(0.55)
    assert both[0]["team_id"] == BOS and both[0]["percentile"] is None
    assert both[0]["tov_pct"] == pytest.approx(0.1)        # read from a column that did not exist


def test_an_older_database_gains_the_new_columns(tmp_path):
    path = tmp_path / "old.db"
    init_db(path)
    c = get_connection(path)
    c.execute("ALTER TABLE synergy_play_types DROP COLUMN poss")
    c.execute("ALTER TABLE synergy_play_types DROP COLUMN score_pct")
    c.execute("ALTER TABLE player_season_stats DROP COLUMN potential_ast")
    c.commit()
    init_db(path)
    assert {"poss", "score_pct"} <= {r["name"] for r in c.execute("PRAGMA table_info(synergy_play_types)")}
    assert "potential_ast" in {r["name"] for r in c.execute("PRAGMA table_info(player_season_stats)")}
    c.close()
