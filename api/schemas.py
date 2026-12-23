"""api/schemas.py — Pydantic request/response models for every endpoint."""

from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Reference
# ---------------------------------------------------------------------------

class Team(BaseModel):
    team_id:      int
    abbreviation: str
    full_name:    str
    conference:   Optional[str] = None
    division:     Optional[str] = None


class Player(BaseModel):
    player_id:  int
    first_name: str
    last_name:  str
    full_name:  str
    position:   Optional[str] = None
    is_active:  bool = True


class RosterEntry(BaseModel):
    player_id:     int
    full_name:     str
    position:      Optional[str] = None
    jersey_number: Optional[str] = None


class RosterPlayer(BaseModel):
    player_id: int
    full_name: str
    position:  Optional[str] = None
    has_stats: bool      # False: no play-type results this season or last


class TeamRoster(BaseModel):
    team_id:      int
    abbreviation: str
    full_name:    str
    players:      list[RosterPlayer]
    five:         Optional[list[int]] = None    # its most-used five, in spots 1 to 5


class SynergyRow(BaseModel):
    play_type:  str
    ppp:        Optional[float] = None
    efg_pct:    Optional[float] = None
    fg_pct:     Optional[float] = None
    tov_pct:    Optional[float] = None
    percentile: Optional[float] = None


# ---------------------------------------------------------------------------
# Data — possessions / shots / matchups
# ---------------------------------------------------------------------------

class Possession(BaseModel):
    possession_id:    int
    period:           int
    start_clock_s:    float
    end_clock_s:      float
    offense_team_id:  int
    defense_team_id:  int
    play_type:        Optional[str] = None
    play_type_source: Optional[str] = None
    outcome:          Optional[str] = None
    points:           int
    start_type:       Optional[str] = None
    video_url:        Optional[str] = None
    game_id:          Optional[str] = None  # populated by /possessions/search


class PossessionSearchRequest(BaseModel):
    season:           Optional[str] = None
    start_type:       Optional[str] = None
    outcome:          Optional[str] = None
    play_type:        Optional[str] = None
    play_type_source: Optional[str] = None
    offense_team_id:  Optional[int] = None
    defense_team_id:  Optional[int] = None
    min_points:       Optional[int] = None
    max_points:       Optional[int] = None
    has_video:        Optional[bool] = None
    limit:            int = Field(50, ge=1, le=500)
    offset:           int = Field(0,  ge=0)


class PossessionSearchResponse(BaseModel):
    total:   int
    limit:   int
    offset:  int
    results: list[Possession]


class Shot(BaseModel):
    event_id:        int
    player_id:       int
    team_id:         int
    period:          int
    action_type:     Optional[str] = None
    shot_type:       Optional[str] = None
    shot_zone_basic: Optional[str] = None
    shot_zone_area:  Optional[str] = None
    shot_distance:   Optional[float] = None
    loc_x:           Optional[float] = None
    loc_y:           Optional[float] = None
    made:            bool


class MatchupRow(BaseModel):
    game_id:             str
    defender_id:         int
    offender_id:         int
    matchup_minutes:     Optional[float] = None
    partial_possessions: Optional[float] = None
    player_points:       Optional[int]   = None
    matchup_fgm:         Optional[int]   = None
    matchup_fga:         Optional[int]   = None
    matchup_fg3m:        Optional[int]   = None
    matchup_fg3a:        Optional[int]   = None


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

class LineupPredictRequest(BaseModel):
    player_ids: list[int] = Field(..., min_length=5, max_length=5)
    season:     str = "2023-24"


class LineupPredictResponse(BaseModel):
    predicted_net_rating: float
    season:               str
    player_ids:           list[int]


class MatchupPredictRequest(BaseModel):
    offense_ids: list[int] = Field(..., min_length=5, max_length=5)
    defense_ids: list[int] = Field(..., min_length=5, max_length=5)
    season:      str = "2023-24"


class MatchupPredictResponse(BaseModel):
    predicted_diff:       float
    offense_net_rating:   float
    defense_net_rating:   float
    season:               str


# ---------------------------------------------------------------------------
# Named plays (playbook)
# ---------------------------------------------------------------------------

class PlaySummary(BaseModel):
    play_id:     str
    name:        str
    family:      Optional[str] = None
    team:        Optional[str] = None
    season:      Optional[str] = None
    source_page: Optional[int] = None
    description: Optional[str] = None


class RoleAction(BaseModel):
    primary_action: str
    description:    Optional[str] = None


class PlayFrame(BaseModel):
    frame:       int
    description: Optional[str] = None
    ball:        Optional[int] = None    # role holding the ball as the frame starts
    players:     list[dict]    # [{role, x, y}]
    actions:     list[dict]    # {actor_role, type, to_x, to_y}, plus target_role and via (bends)


class PlayDetail(PlaySummary):
    role_actions: dict[str, RoleAction]
    shooters:     list[int]
    frames:       list[PlayFrame]


# ---------------------------------------------------------------------------
# Matchups: five attackers against five defenders
# ---------------------------------------------------------------------------

class MatchupRequest(BaseModel):
    """Players are in lineup order, 1 to 5. Defender 1 guards attacker 1, and so on."""
    season:      str
    offense_ids: list[int] = Field(..., min_length=5, max_length=5)
    defense_ids: Optional[list[int]] = Field(None, min_length=5, max_length=5)   # None: an average defence
    by:          Literal["success", "points"] = "success"
    swap:        bool = True    # match players to roles by what they do. False: spot 1 plays role 1, and so on
    starter_id:  Optional[int] = None    # the attacker who starts with the ball. None: whoever suits the play

    @model_validator(mode="after")
    def everyone_once(self):
        ids = [*self.offense_ids, *(self.defense_ids or [])]
        if len(set(ids)) != len(ids):
            raise ValueError("the same player is picked twice")
        if self.starter_id is not None and self.starter_id not in self.offense_ids:
            raise ValueError("whoever starts with the ball must be on offense")
        return self


class PlayOption(BaseModel):
    """One way the play can end. Everything after `share` is None when there is no data."""
    role:          int
    action:        str
    player_id:     int
    player_name:   str
    defender_id:   Optional[int]   = None
    defender_name: Optional[str]   = None
    share:         float                     # how often the ball is assumed to end up here
    score:         Optional[float] = None    # chance this player scores doing this, average defender
    league_score:  Optional[float] = None
    points:        Optional[float] = None
    possessions:   Optional[int]   = None    # what `score` rests on, this season and last
    defender_edge: Optional[float] = None    # change in `score` caused by the defender


class PlayEstimate(BaseModel):
    """`success` and `points` are None when the first option's player has no data."""
    success: Optional[float]
    points:  Optional[float]
    options: list[PlayOption]


class PlayProbabilityResponse(PlayEstimate):
    play_id:         str
    season:          str
    average_success: float           # an average half-court possession, to compare with
    average_points:  float
    roles:           dict[int, int]  # role to player_id


class RankedPlay(BaseModel):
    play_id: str
    name:    str
    team:    Optional[str] = None
    family:  Optional[str] = None
    season:  Optional[str] = None
    page:    Optional[int] = None


class PlayGroup(PlayEstimate):
    """Plays with the same players doing the same jobs in the same order. The
    estimate cannot tell them apart, so they are ranked as one."""
    plays: list[RankedPlay]


class RankResponse(BaseModel):
    season:          str
    average_success: float
    average_points:  float
    groups:          list[PlayGroup]    # best first
    not_rated:       list[PlayGroup]    # nobody suitable has stats for the first option
