"""
Test the play estimates against results they have not seen.

    uv run python -m ml.check_estimates                  # needs two seasons of stats loaded
    uv run python -m ml.check_estimates --season 2025-26

Predicts one season using only the two before it, with the same constants the app
uses, then answers three questions:

1. When we say 45%, does the player score 45% of the time?
2. Does knowing the defender improve a prediction? (one request to stats.nba.com)
3. How much does the ranking depend on the assumed split between options?

What it cannot test is a named play. Nobody publishes which play a team ran.
"""

import argparse

import numpy as np
import pandas as pd

from db.database import get_connection
from ingestion.utils import rate_limited_call
from ml import play_probability as pp
from ml.rosters import team_rosters


def load(conn, season: str):
    """Stats from before `season`, weighted as the app does, and that season's results."""
    seasons = [pp.previous_season(season), pp.previous_season(pp.previous_season(season))]
    players = pd.read_sql(
        "SELECT * FROM synergy_play_types WHERE poss > 0 AND score_pct IS NOT NULL", conn)
    teams = pd.read_sql("SELECT * FROM team_play_types", conn)
    for df in (players, teams):
        df["made"], df["pts"] = df["poss"] * df["score_pct"], df["poss"] * df["ppp"]
    if not (players["season"] == seasons[0]).any() or not (players["season"] == season).any():
        raise SystemExit(f"Load {seasons[0]} and {season} first (ingestion.ingest_analytics).")
    before = players[players["season"].isin(seasons)].copy()
    before[["poss", "made", "pts"]] = before[["poss", "made", "pts"]].mul(
        np.where(before["season"] == seasons[0], 1.0, pp.LAST_SEASON_WEIGHT), axis=0)
    before = before.groupby(["type_grouping", "play_type", "player_id"])[["poss", "made", "pts"]].sum()
    league = teams[teams["season"] == seasons[0]].groupby("play_type")[["poss", "made", "pts"]].sum()
    league["score"], league["ppp"] = league["made"] / league["poss"], league["pts"] / league["poss"]
    team = teams[teams["season"] == seasons[0]].pivot(index="team_id", columns="play_type", values="ppp")
    return before, players[players["season"] == season], league, team


def check_attackers(before, now, league) -> None:
    now = now[now["type_grouping"] == "offensive"].set_index(["play_type", "player_id"])[["poss", "made"]]
    d = now.join(before.loc["offensive"].add_suffix("_before"), how="inner").reset_index()
    average = d["play_type"].map(league["score"])
    d["says"] = (d["made_before"] + pp.ATTACKER_PRIOR * average) / (d["poss_before"] + pp.ATTACKER_PRIOR)
    bands = pd.cut(d["says"], [0, 0.40, 0.45, 0.50, 0.55, 0.60, 1])
    print(f"\n1. Chance to score: {len(d)} player and job pairs, {d['poss'].sum():,} possessions")
    print("   we said   it was   possessions")
    for _, g in d.groupby(bands, observed=True):
        print(f"   {np.average(g['says'], weights=g['poss']):6.1%}   {g['made'].sum() / g['poss'].sum():6.1%}"
              f"   {g['poss'].sum():,}")

    def error(p):
        return -(d["made"] * np.log(p) + (d["poss"] - d["made"]) * np.log(1 - p)).sum() / d["poss"].sum()
    raw = ((d["made_before"] + 0.5) / (d["poss_before"] + 1)).clip(0.02, 0.98)
    print(f"   error: ours {error(d['says']):.4f}, league average {error(average):.4f}, "
          f"past numbers taken at face value {error(raw):.4f}")


def check_defenders(conn, season, before, league, team) -> None:
    from nba_api.stats.endpoints import leagueseasonmatchups

    jobs = league.index
    m = rate_limited_call(leagueseasonmatchups.LeagueSeasonMatchups, season=season,
                          season_type_playoffs="Regular Season", per_mode_simple="Totals").get_data_frames()[0]
    m["used"] = m["MATCHUP_FGA"] + m["MATCHUP_TOV"] + 0.44 * m["MATCHUP_FTA"]

    def table(side, column):
        return before.loc[side][column].unstack("play_type").reindex(columns=jobs).fillna(0)
    poss, pts = table("offensive", "poss"), table("offensive", "pts")
    regular = poss.sum(axis=1) >= 100
    mix = poss[regular].div(poss[regular].sum(axis=1), axis=0)
    own = (mix * ((pts + pp.ATTACKER_PRIOR * league["ppp"]) / (poss + pp.ATTACKER_PRIOR))[regular]).sum(axis=1)
    m = m[(m["used"] > 0) & m["OFF_PLAYER_ID"].isin(own.index)]

    used, got = m["used"].to_numpy(), (m["PLAYER_PTS"] / m["used"]).to_numpy()
    base = own.reindex(m["OFF_PLAYER_ID"]).to_numpy()
    plays_for = dict(conn.execute("SELECT player_id, team_id FROM rosters WHERE season = ?", (season,)).fetchall())
    edge = (team[jobs] / league["ppp"]).reindex(m["DEF_PLAYER_ID"].map(plays_for)).fillna(1).to_numpy() - 1
    d_poss, d_pts = (table("defensive", c).reindex(m["DEF_PLAYER_ID"]).fillna(0).to_numpy() for c in ("poss", "pts"))
    expected = league["ppp"].to_numpy() * (1 + pp.TEAM_DEFENCE_SHARE * edge)
    allowed = (d_pts + pp.DEFENDER_PRIOR * expected) / (d_poss + pp.DEFENDER_PRIOR)
    effect = (mix.reindex(m["OFF_PLAYER_ID"]).to_numpy() * allowed / league["ppp"].to_numpy()).sum(axis=1)

    def error(prediction):
        level = (got * used).sum() / (prediction * used).sum()     # seasons differ in overall scoring
        return (used * (got - level * prediction) ** 2).sum() / used.sum()
    level = (got * used).sum() / (base * used).sum()
    said, left = level * base * (effect - 1), got - level * base
    slope = (used * said * left).sum() / (used * said**2).sum()
    margin = 1.96 * np.sqrt(((used * said * (left - slope * said)) ** 2).sum()) / (used * said**2).sum()
    flat, attacker, both = error(np.ones(len(m))), error(base), error(base * effect)
    print(f"\n2. Defenders: {len(m):,} pairs, {used.sum():,.0f} possessions")
    print(f"   error falls {(flat - attacker) / flat:.2%} by knowing the attacker, "
          f"and {(attacker - both) / attacker:.3%} more by knowing the defender")
    print(f"   when we say a defender changes a result by 1 point, it changes by {slope:.2f} (give or take {margin:.2f})")
    print(f"   typical size of the effect: {np.sqrt(np.average((effect - 1) ** 2, weights=used)):.1%}")


def check_split(conn, season) -> None:
    fives = [t["five"] for t in team_rosters(conn, season) if t["five"]]
    plays = pp.load_plays_to_rank(conn)
    if not fives or not plays:
        print("\n3. Skipped: needs rosters and plays.")
        return

    def everything(share):
        keep, pp.FIRST_OPTION_SHARE = pp.FIRST_OPTION_SHARE, share
        try:
            out = []
            for i, five in enumerate(fives):
                rated, _ = pp.Matchup(conn, season, five, fives[i - 1]).rank(plays)
                out.append({p["play_id"]: g.estimate.success for g in rated for p in g.plays})
            return out
        finally:
            pp.FIRST_OPTION_SHARE = keep
    normal = everything(pp.FIRST_OPTION_SHARE)
    print(f"\n3. The assumed split, over {len(fives)} matchups")
    for share in (0.35, 0.65):
        pairs = [(pd.Series(a), pd.Series(b)) for a, b in zip(normal, everything(share))]
        order = np.mean([a.corr(b, method="spearman") for a, b in pairs])
        move = np.mean([(a - b).abs().mean() for a, b in pairs])
        top = np.mean([len(set(a.nlargest(100).index) & set(b.nlargest(100).index)) for a, b in pairs])
        print(f"   first option gets {share:.0%} instead of {pp.FIRST_OPTION_SHARE:.0%}: order agrees "
              f"{order:.2f} (1 = same), {top:.0f} of the top 100 stay, chances move {move * 100:.1f} points")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--season", help="the season to predict (default: newest loaded)")
    args = parser.parse_args()
    db = get_connection()
    chosen = args.season or db.execute("SELECT MAX(season) FROM team_play_types").fetchone()[0]
    if chosen is None:
        raise SystemExit("No stats loaded. Run ingestion.ingest_analytics first.")
    print(f"Predicting {chosen} from the seasons before it.")
    earlier, results, averages, team_rates = load(db, chosen)
    check_attackers(earlier, results, averages)
    check_defenders(db, chosen, earlier, averages, team_rates)
    check_split(db, chosen)
