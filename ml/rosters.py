"""Who can be picked for a season, and the five each team really plays most."""

import json
import sqlite3

from ml.play_probability import previous_season


def team_rosters(conn: sqlite3.Connection, season: str) -> list[dict]:
    """Every team with its players, best scorers first, and a default five.

    `has_stats` is False for a player with no play-type results this season or last,
    so the page can say so before anyone picks them. `five` is None when the team
    has fewer than five players.
    """
    teams = {
        r["team_id"]: {**dict(r), "players": [], "five": None}
        for r in conn.execute("SELECT team_id, abbreviation, full_name FROM teams ORDER BY full_name")
    }
    size = {}       # small and quick to big: decides who gets which spot
    team_of = {}
    for r in conn.execute(
        """
        SELECT r.team_id, p.player_id, p.first_name || ' ' || p.last_name AS full_name, p.position,
               s.pts_pg, COALESCE(s.reb_pg, 0) - COALESCE(s.ast_pg, 0) AS inside,
               EXISTS (SELECT 1 FROM synergy_play_types x
                       WHERE x.player_id = p.player_id AND x.season IN (r.season, ?)
                         AND x.type_grouping = 'offensive' AND x.poss > 0) AS has_stats
        FROM rosters r
        JOIN players p ON p.player_id = r.player_id
        LEFT JOIN player_season_stats s ON s.player_id = r.player_id AND s.season = r.season
        WHERE r.season = ?
        ORDER BY s.pts_pg DESC, p.last_name
        """,
        (previous_season(season), season),
    ):
        if r["player_id"] in team_of:
            continue
        team_of[r["player_id"]] = r["team_id"]
        size[r["player_id"]] = ("GFC".find(r["position"] or "F"), r["inside"])
        teams[r["team_id"]]["players"].append({
            "player_id": r["player_id"], "full_name": r["full_name"],
            "position": r["position"], "has_stats": bool(r["has_stats"]),
        })

    # The most-used five whose players are all still on the team.
    for r in conn.execute("SELECT player_ids FROM lineup_stats WHERE season = ? ORDER BY min DESC", (season,)):
        five = json.loads(r["player_ids"])
        on = {team_of.get(p) for p in five}
        if len(on) == 1 and None not in on and teams[team := on.pop()]["five"] is None:
            teams[team]["five"] = five
    out = [t for t in teams.values() if t["players"]]
    for t in out:
        if t["five"] is None and len(t["players"]) >= 5:
            t["five"] = [p["player_id"] for p in t["players"][:5]]
        if t["five"]:
            # Guards, then forwards, then centres. Within each, passers before rebounders.
            t["five"].sort(key=size.get)
    return out
