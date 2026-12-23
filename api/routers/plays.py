"""api/routers/plays.py — The play library, and how each play does in a matchup."""

import sqlite3
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from api.deps import get_db
from api.schemas import (
    MatchupRequest, PlayDetail, PlayEstimate, PlayFrame, PlayGroup, PlayOption, PlayProbabilityResponse,
    PlaySummary, RankedPlay, RankResponse, RoleAction,
)
from ml.play_probability import (
    Estimate, Matchup, NoStats, list_plays as list_plays_db, load_play_from_db, load_plays_to_rank,
)

router = APIRouter()


@router.get("/plays", response_model=list[PlaySummary])
def list_plays(
    team:   Optional[str] = Query(None),
    family: Optional[str] = Query(None),
    season: Optional[str] = Query(None),
    conn:   sqlite3.Connection = Depends(get_db),
):
    rows = list_plays_db(conn, team=team, family=family, season=season)
    return [PlaySummary(**r) for r in rows]


@router.get("/plays/{play_id}", response_model=PlayDetail)
def get_play(play_id: str, conn: sqlite3.Connection = Depends(get_db)):
    play = _play_or_404(conn, play_id)
    return PlayDetail(
        play_id=play["play_id"],
        name=play["name"],
        family=play["family"],
        team=play["team"],
        season=play["season"],
        source_page=play["source_page"],
        description=play.get("description"),
        role_actions={
            role: RoleAction(**info) for role, info in play["role_actions"].items()
        },
        shooters=play["shooters"],
        frames=[PlayFrame(**f) for f in play["frames"]],
    )


@router.post("/plays/rank", response_model=RankResponse)
def rank_plays(req: MatchupRequest, conn: sqlite3.Connection = Depends(get_db)):
    """Every play in the library for this matchup, best first."""
    matchup, names = _matchup(conn, req)
    rated, not_rated = matchup.rank(load_plays_to_rank(conn), **_how(req))

    def out(group) -> PlayGroup:
        return PlayGroup(
            **_estimate(group.estimate, matchup, names).model_dump(),
            plays=[RankedPlay(**p, page=p["source_page"]) for p in group.plays],
        )
    return RankResponse(
        season=req.season, average_success=matchup.average_success, average_points=matchup.average_points,
        groups=[out(g) for g in rated], not_rated=[out(g) for g in not_rated],
    )


@router.post("/plays/{play_id}/probability", response_model=PlayProbabilityResponse)
def play_probability(play_id: str, req: MatchupRequest, conn: sqlite3.Connection = Depends(get_db)):
    """How likely one play is to score in this matchup, and why."""
    play = _play_or_404(conn, play_id)
    matchup, names = _matchup(conn, req)
    estimate = matchup.rate(play, **_how(req))
    return PlayProbabilityResponse(
        **_estimate(estimate, matchup, names).model_dump(),
        play_id=play_id, season=req.season,
        average_success=matchup.average_success, average_points=matchup.average_points,
        roles={role: req.offense_ids[spot] for role, spot in enumerate(estimate.assignment, start=1)},
    )


def _how(req: MatchupRequest) -> dict:
    starter = None if req.starter_id is None else req.offense_ids.index(req.starter_id)
    return {"by": req.by, "swap": req.swap, "starter": starter}


def _play_or_404(conn: sqlite3.Connection, play_id: str) -> dict:
    play = load_play_from_db(conn, play_id)
    if play is None:
        raise HTTPException(status_code=404, detail=f"Play {play_id!r} not found")
    return play


def _matchup(conn: sqlite3.Connection, req: MatchupRequest) -> tuple[Matchup, dict[int, str]]:
    ids = [*req.offense_ids, *(req.defense_ids or [])]
    names = dict(conn.execute(
        f"SELECT player_id, first_name || ' ' || last_name FROM players WHERE player_id IN ({','.join('?' * len(ids))})",
        ids).fetchall())
    if unknown := [i for i in ids if i not in names]:
        raise HTTPException(status_code=404, detail=f"No such player: {', '.join(map(str, unknown))}")
    try:
        return Matchup(conn, req.season, req.offense_ids, req.defense_ids), names
    except NoStats as exc:
        raise HTTPException(
            status_code=404,
            detail=f"{exc} Run: uv run python -m ingestion.ingest_analytics --season {req.season}",
        ) from exc


def _estimate(estimate: Estimate, matchup: Matchup, names: dict[int, str]) -> PlayEstimate:
    options = []
    for o in estimate.options:
        player = matchup.offense_ids[o.spot]
        defender = matchup.defense_ids[o.spot] if matchup.defense_ids else None
        options.append(PlayOption(
            role=o.role, action=o.action, share=o.share,
            player_id=player, player_name=names[player],
            defender_id=defender, defender_name=names.get(defender),
            **({"score": o.skill.score, "league_score": o.skill.league_score, "points": o.skill.points,
                "possessions": o.skill.possessions, "defender_edge": o.skill.defender_edge} if o.skill else {}),
        ))
    return PlayEstimate(success=estimate.success, points=estimate.points, options=options)
