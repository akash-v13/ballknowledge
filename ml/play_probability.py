"""
How likely is a play to score, with these five players against those five?

The chance starts from an average half-court possession and moves up or down with
two things: how well each player does the job the play gives them, and how well the
player guarding them stops that job.

Why not start from the player's own scoring rate? Because the rates are not
comparable between jobs. A cut scores 65% of the time, but only cuts that got the
ball are counted. Ranked on raw rates, every team would be told to run cuts. So a
player is compared with the league at the same job, and only the difference counts.

A play lists its options in order. Nobody publishes how often each option ends up
with the ball, so there is one plain assumption: an average player takes half of the
possessions as the first option, the second takes half of what is left, and so on.
Someone who passes more than most takes fewer and leaves more to the others. The rest
is the five's ordinary offence.

Players are matched to roles by what they do, not by position. Play-type numbers only
count who finished a possession, so they miss a playmaker like Draymond Green, who
runs the offence and passes to the shooter. Passes that led to a shot show him.

The numbers below were chosen by predicting a season from the ones before it.
`python -m ml.check_estimates` repeats that test. docs/data-and-models.md explains
the results and what the estimate still ignores.
"""

import json
import math
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import permutations
from typing import Optional

LAST_SEASON_WEIGHT = 0.5    # a possession last season counts half of one this season
ATTACKER_PRIOR = 150        # average possessions mixed in, so a hot week is not a skill
DEFENDER_PRIOR = 800        # far more, because defenders' numbers repeat far less
TEAM_DEFENCE_SHARE = 0.5    # half of a team's edge on defence shows up in later games
FIRST_OPTION_SHARE = 0.5    # an assumption, not a measurement (see above)
REGULAR = 50                # possessions that show a player really does a job
PLAYMAKER = 9.0             # passes to a shot per 36 minutes. Half of the league's regular
                            # pick-and-roll handlers make this many, and so do Green and Sabonis
CLOSE = 0.02                # too close to call: about half a percentage point

HALF_COURT = ("PRBallHandler", "PRRollMan", "Isolation", "Postup", "Spotup", "Handoff", "Cut", "OffScreen")

# Which lineup spot plays each role. Guards and wings can trade roles 1-3 and bigs
# can trade 4-5. The first entry keeps everyone in their own spot.
OWN_SPOTS = (0, 1, 2, 3, 4)
ASSIGNMENTS = [(*wings, *bigs) for wings in permutations((0, 1, 2)) for bigs in permutations((3, 4))]


def with_big_on_the_ball(big: int, role: int) -> list[tuple[int, ...]]:
    """Assignments where a big plays `role` (1-3). The others close up behind him: the
    two smallest take the other outside roles and the next two play inside."""
    a, b, c, d = (s for s in OWN_SPOTS if s != big)
    out = []
    for outside in permutations((a, b)):
        for inside in permutations((c, d)):
            spots = [*outside]
            spots.insert(role - 1, big)
            out.append((*spots, *inside))
    return out


class NoStats(Exception):
    """The season has no play-type stats, so nothing can be estimated."""


@dataclass
class Skill:
    """One player doing one job, against the player guarding them."""
    score:         float    # chance the player scores doing this, against an average defender
    points:        float
    league_score:  float
    possessions:   int      # how many this rests on, both seasons, unweighted
    score_lift:    float    # better than the league at this job, defender included (log-odds)
    points_lift:   float    # the same for points (log-ratio)
    defender_edge: Optional[float]    # change in the chance caused by the defender. None: no defence picked


@dataclass
class Option:
    role:        int
    spot:        int        # 0-4, the place in the lineup of whoever plays the role
    action:      str
    share:       float
    skill:       Optional[Skill]    # None: this player has no stats for the job


@dataclass
class Estimate:
    success:    Optional[float]     # chance of at least one point. None: not enough data
    points:     Optional[float]
    options:    list[Option]
    assignment: tuple[int, ...]     # assignment[role - 1] is the spot that plays it


@dataclass
class Group:
    """Plays the estimate cannot tell apart: same players, same jobs, same order."""
    estimate: Estimate
    plays:    list[dict] = field(default_factory=list)


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


def _chance(log_odds: float) -> float:
    return 1 / (1 + math.exp(-log_odds))


def previous_season(season: str) -> str:
    start = int(season[:4]) - 1
    return f"{start}-{(start + 1) % 100:02d}"


class Matchup:
    """Five attackers against five defenders. Spot 1 guards spot 1, and so on, and a
    defender stays with their player when the attackers trade roles."""

    def __init__(self, conn: sqlite3.Connection, season: str, offense_ids: list[int],
                 defense_ids: Optional[list[int]] = None):
        if len(offense_ids) != 5 or (defense_ids is not None and len(defense_ids) != 5):
            raise ValueError("each side needs exactly five players")
        self.season, self.offense_ids, self.defense_ids = season, offense_ids, defense_ids
        self._load(conn)
        self._load_passing(conn)
        self._skills: dict[tuple[int, str], Optional[Skill]] = {}
        self.usual_score, self.usual_points = self._ordinary_offence()

    # -- data -------------------------------------------------------------------

    def _load(self, conn: sqlite3.Connection) -> None:
        seasons = (self.season, previous_season(self.season))
        weight = {seasons[0]: 1.0, seasons[1]: LAST_SEASON_WEIGHT}

        # [possessions, scores, points] added up
        league = defaultdict(lambda: [0.0, 0.0, 0.0])
        teams = defaultdict(lambda: [0.0, 0.0, 0.0])
        for r in conn.execute("SELECT * FROM team_play_types WHERE season IN (?, ?)", seasons):
            row = (r["poss"], r["poss"] * r["score_pct"], r["poss"] * r["ppp"])
            for i, value in enumerate(row):
                teams[r["team_id"], r["play_type"]][i] += weight[r["season"]] * value
                if r["season"] == self.season:
                    league[r["play_type"]][i] += value
        if not any(league[a][0] for a in HALF_COURT):
            raise NoStats(f"No play-type stats for {self.season}.")
        self.league = {a: (made / poss, pts / poss) for a, (poss, made, pts) in league.items() if poss}
        self._teams = {k: (made / poss, pts / poss) for k, (poss, made, pts) in teams.items() if poss}
        poss, made, pts = (sum(league[a][i] for a in HALF_COURT) for i in range(3))
        self.average_success, self.average_points = made / poss, pts / poss

        ids = [*self.offense_ids, *(self.defense_ids or [])]
        marks = ",".join("?" * len(ids))
        self._players = defaultdict(lambda: [0.0, 0.0, 0.0, 0])      # as above, plus the plain count
        for r in conn.execute(
            f"""SELECT player_id, season, play_type, type_grouping, poss, ppp, score_pct
                FROM synergy_play_types
                WHERE player_id IN ({marks}) AND season IN (?, ?) AND poss > 0 AND score_pct IS NOT NULL""",
            (*ids, *seasons),
        ):
            total, w = self._players[r["type_grouping"], r["player_id"], r["play_type"]], weight[r["season"]]
            for i, value in enumerate((r["poss"], r["poss"] * r["score_pct"], r["poss"] * r["ppp"])):
                total[i] += w * value
            total[3] += r["poss"]
        self._team_of = dict(conn.execute(
            f"SELECT player_id, team_id FROM rosters WHERE season = ? AND player_id IN ({marks})",
            (self.season, *ids)).fetchall())

    def _load_passing(self, conn: sqlite3.Connection) -> None:
        """For each attacker: how much more (or less) than average he finishes what he
        starts, and how often he sets up a shot. Average where the data is missing."""
        seasons = (self.season, previous_season(self.season))
        rows = conn.execute(
            """SELECT s.player_id, s.season, s.minutes, s.potential_ast AS passes, COALESCE(o.own, 0) AS own
               FROM (SELECT player_id, season, SUM(minutes) AS minutes, SUM(potential_ast) AS potential_ast
                     FROM player_season_stats WHERE season IN (?, ?) AND potential_ast IS NOT NULL
                     GROUP BY player_id, season) s
               LEFT JOIN (SELECT player_id, season, SUM(poss) AS own FROM synergy_play_types
                          WHERE type_grouping = 'offensive' AND season IN (?, ?)
                          GROUP BY player_id, season) o
                 ON o.player_id = s.player_id AND o.season = s.season""",
            (*seasons, *seasons)).fetchall()
        league = [sum(r[k] for r in rows) for k in ("minutes", "passes", "own")]
        self.finishing, self.playmaking = [1.0] * 5, [0.0] * 5
        if not all(league):
            return
        average_finish, average_rate = league[2] / (league[1] + league[2]), league[1] / league[0]
        for spot, player in enumerate(self.offense_ids):
            minutes = passes = own = 0.0
            for r in rows:
                if r["player_id"] == player:
                    w = 1.0 if r["season"] == self.season else LAST_SEASON_WEIGHT
                    minutes, passes, own = minutes + w * r["minutes"], passes + w * r["passes"], own + w * r["own"]
            # A little average mixed in, so a player with one good night is not a playmaker.
            finish = (own + 100 * average_finish) / (own + passes + 100)
            self.finishing[spot] = finish / average_finish
            self.playmaking[spot] = 36 * (passes + 200 * average_rate) / (minutes + 200)

    # -- one player, one job ------------------------------------------------------

    def skill(self, spot: int, action: str) -> Optional[Skill]:
        """None when the player has no recorded possessions doing this."""
        if (spot, action) not in self._skills:
            self._skills[spot, action] = self._skill(spot, action)
        return self._skills[spot, action]

    def _skill(self, spot: int, action: str) -> Optional[Skill]:
        key = ("offensive", self.offense_ids[spot], action)
        if key not in self._players or action not in self.league:
            return None
        poss, made, pts, count = self._players[key]
        avg_score, avg_points = self.league[action]
        score = (made + ATTACKER_PRIOR * avg_score) / (poss + ATTACKER_PRIOR)
        points = (pts + ATTACKER_PRIOR * avg_points) / (poss + ATTACKER_PRIOR)

        d_score = d_points = 0.0
        edge = None
        if self.defense_ids is not None:
            allowed, allowed_points = self._allowed(self.defense_ids[spot], action)
            d_score = _logit(allowed) - _logit(avg_score)
            d_points = math.log(allowed_points / avg_points)
            edge = _chance(_logit(score) + d_score) - score
        return Skill(
            score=score, points=points, league_score=avg_score, possessions=count,
            score_lift=_logit(score) - _logit(avg_score) + d_score,
            points_lift=math.log(points / avg_points) + d_points,
            defender_edge=edge,
        )

    def _allowed(self, defender_id: int, action: str) -> tuple[float, float]:
        """What this defender gives up. Mostly their team's record, since players' own
        numbers barely repeat. Cuts and putbacks are only recorded for teams."""
        average = self.league[action]
        team = self._teams.get((self._team_of.get(defender_id), action), average)
        expected = [a + TEAM_DEFENCE_SHARE * (t - a) for a, t in zip(average, team)]
        key = ("defensive", defender_id, action)
        poss, made, pts, _ = self._players[key] if key in self._players else (0.0, 0.0, 0.0, 0)
        return tuple((got + DEFENDER_PRIOR * e) / (poss + DEFENDER_PRIOR) for got, e in zip((made, pts), expected))

    def _ordinary_offence(self) -> tuple[float, float]:
        """The five's average edge over everything they do, for when a play breaks down."""
        total = score = points = 0.0
        for spot, player in enumerate(self.offense_ids):
            for action in HALF_COURT:
                if (s := self.skill(spot, action)) is not None:
                    poss = self._players["offensive", player, action][0]
                    total, score, points = total + poss, score + poss * s.score_lift, points + poss * s.points_lift
        return (score / total, points / total) if total else (0.0, 0.0)

    # -- plays --------------------------------------------------------------------

    def rate(self, play: dict, by: str = "success", swap: bool = True, starter: Optional[int] = None) -> Estimate:
        """Rate one play, giving each role to whoever suits it best. `by` is what "best"
        means: "success" or "points". `swap=False` keeps everyone in their spot.
        `starter` is the spot of the player who must start with the ball."""
        tried = [self._try(play, a) for a in self._assignments(play, swap, starter)]

        # First someone who really does each job, then as much data as possible. A player
        # with 25 pick and rolls is rated near the league average, and that alone must not
        # put him ahead of a real ball handler.
        def fit(t):
            estimate, *_ = t
            known = [o for o in estimate.options if o.skill]
            return estimate.success is not None, sum(map(self._does, known)), len(known)
        most = max(map(fit, tried))
        tried = [t for t in tried if fit(t) == most]

        # Then the better number. When it is too close to call, the ball starts with the
        # better passer, as in real life.
        column = 1 if by == "success" else 2
        top = max(t[column] for t in tried)
        tried = [t for t in tried if t[column] >= top - CLOSE]
        start = play.get("ball")
        if start:
            return max(tried, key=lambda t: (self.playmaking[t[0].assignment[start - 1]], t[column]))[0]
        return max(tried, key=lambda t: t[column])[0]

    def _assignments(self, play: dict, swap: bool, starter: Optional[int]) -> list[tuple[int, ...]]:
        if not swap:
            return [OWN_SPOTS]
        start = play.get("ball")
        on_ball = {start, *(int(r) for r, a in play["role_actions"].items() if a["primary_action"] == "PRBallHandler")}
        out = list(ASSIGNMENTS)
        for big in (3, 4):
            if self.playmaking[big] >= PLAYMAKER or big == starter:
                for role in sorted(on_ball & {1, 2, 3}):
                    out += with_big_on_the_ball(big, role)
        if starter is None or not start:
            return out
        # Someone small can be asked to start a play that begins with a big.
        chosen = [a for a in out if a[start - 1] == starter]
        return chosen or [a for a in permutations(OWN_SPOTS) if a[start - 1] == starter]

    def _does(self, option: Option) -> bool:
        """Is this a job he really does? Running a pick and roll also counts when he
        mostly passes out of it, which play-type numbers do not record."""
        return option.skill.possessions >= REGULAR or (
            option.action == "PRBallHandler" and self.playmaking[option.spot] >= PLAYMAKER)

    def _try(self, play: dict, assignment: tuple[int, ...]) -> tuple[Estimate, float, float]:
        options, left = [], 1.0
        for role in play["shooters"]:
            action, spot = play["role_actions"][str(role)]["primary_action"], assignment[role - 1]
            share = left * FIRST_OPTION_SHARE * self.finishing[spot]
            left -= share
            options.append(Option(role, spot, action, share, self.skill(spot, action)))

        known = [o for o in options if o.skill]
        rest = 1 - sum(o.share for o in known)
        log_odds = _logit(self.average_success) + rest * self.usual_score + sum(
            o.share * o.skill.score_lift for o in known)
        log_points = math.log(self.average_points) + rest * self.usual_points + sum(
            o.share * o.skill.points_lift for o in known)
        has_first = options[0].skill is not None        # without it there is no play to rate
        return Estimate(
            success=_chance(log_odds) if has_first else None,
            points=math.exp(log_points) if has_first else None,
            options=options, assignment=assignment,
        ), log_odds, log_points

    def rank(self, plays: list[dict], by: str = "success", swap: bool = True,
             starter: Optional[int] = None) -> tuple[list[Group], list[Group]]:
        """All plays, best first, then those with too little data to rate."""
        groups: dict[tuple, Group] = {}
        for play in plays:
            estimate = self.rate(play, by, swap, starter)
            if estimate.success is None:       # which player came closest says nothing here
                key = (None, estimate.options[0].action, estimate.options[0].role > 3)
            else:
                key = tuple((o.spot, o.action) for o in estimate.options)
            groups.setdefault(key, Group(estimate)).plays.append(play)
        rated = [g for g in groups.values() if g.estimate.success is not None]
        rated.sort(key=lambda g: getattr(g.estimate, by), reverse=True)
        return rated, [g for g in groups.values() if g.estimate.success is None]


# ---------------------------------------------------------------------------
# The play library
# ---------------------------------------------------------------------------

def load_play_from_db(conn: sqlite3.Connection, play_id: str) -> Optional[dict]:
    """Return the play dict (with parsed JSON columns) or None."""
    row = conn.execute(
        """
        SELECT play_id, name, family, team, season, source_page,
               description, role_actions, shooters, frames
        FROM plays WHERE play_id = ?
        """,
        (play_id,),
    ).fetchone()
    if row is None:
        return None
    out = dict(row)
    for column in ("role_actions", "shooters", "frames"):
        out[column] = json.loads(out[column])
    out["ball"] = out["frames"][0].get("ball") if out["frames"] else None
    return out


def load_plays_to_rank(conn: sqlite3.Connection) -> list[dict]:
    """Every play, without its drawing."""
    rows = conn.execute(
        "SELECT play_id, name, family, team, season, source_page, role_actions, shooters, "
        "       json_extract(frames, '$[0].ball') AS ball "     # the role that starts with it
        "FROM plays ORDER BY team, name, play_id"
    ).fetchall()
    return [{**dict(r), "role_actions": json.loads(r["role_actions"]), "shooters": json.loads(r["shooters"])}
            for r in rows]


def list_plays(
    conn: sqlite3.Connection,
    team: Optional[str] = None,
    family: Optional[str] = None,
    season: Optional[str] = None,
) -> list[dict]:
    """Return a list of play summaries matching the filters."""
    where: list[str] = []
    params: list = []
    if team:
        where.append("team = ?"); params.append(team)
    if family:
        where.append("family = ?"); params.append(family)
    if season:
        where.append("season = ?"); params.append(season)
    sql = (
        "SELECT play_id, name, family, team, season, source_page, description "
        "FROM plays"
    )
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY team, family, name"
    return [dict(r) for r in conn.execute(sql, params).fetchall()]
