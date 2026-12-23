"""
ingestion/build_library.py — Build the play library from the playbook PDFs.

Two sources, each used for what it is good at:

  the PDF    titles, teams, positions, arrows, screens, handoffs, captions.
             Read exactly by `vector_geometry`, so never estimated.
  Claude     what the play means: a description, each role's Synergy action and
             the likely shooters. Written by Claude Code, with no API key.

How a rebuild works:

  1. python -m ingestion.build_library export --out work/
     Writes the plays as short text, in batches, with a picture of each page.
  2. Claude reads each batch and saves its answers as work/answers/batch_NN.json.
     The instructions it follows are in ingestion/play_meaning_guide.md.
  3. python -m ingestion.build_library build --answers work/answers
     Joins the two and writes plays/<team>/<id>.yaml.

If only the parser improves, skip Claude:

     python -m ingestion.build_library build
     Keeps the meaning already in plays/ and refreshes the geometry.
"""

import argparse
import json
import logging
import pathlib
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

import yaml

from ingestion.audit_plays import BOOKS, KIND_TO_ACTION
from ingestion.load_plays import validate_play
from ingestion.vector_geometry import Diagram, Mark, Point, dist, distance_to_path, parse_page
from ml.features import SYNERGY_PLAY_TYPES

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s  %(message)s")
logger = logging.getLogger(__name__)

PLAYS_DIR = pathlib.Path(__file__).parent.parent / "plays"
CORRECTIONS = pathlib.Path(__file__).parent / "play_corrections.yaml"

TEAMS = {
    "Hawks": "ATL", "Celtics": "BOS", "Nets": "BKN", "Hornets": "CHA", "Bulls": "CHI",
    "Cavaliers": "CLE", "Mavericks": "DAL", "Nuggets": "DEN", "Pistons": "DET",
    "Warriors": "GSW", "Rockets": "HOU", "Pacers": "IND", "Clippers": "LAC", "Lakers": "LAL",
    "Grizzlies": "MEM", "Heat": "MIA", "Bucks": "MIL", "Timberwolves": "MIN",
    "Pelicans": "NOP", "Knicks": "NYK", "Thunder": "OKC", "Magic": "ORL", "76ers": "PHI",
    "Suns": "PHX", "Blazers": "POR", "Kings": "SAC", "Spurs": "SAS", "Raptors": "TOR",
    "Jazz": "UTA", "Wizards": "WAS",
}

# A word in the play's own name says more than the section it is filed under:
# "SOB - Chicago" sits under "Half Court Sets". COB is an inbound from the corner.
FAMILY_IN_NAME = {
    "SOB": "SLOB", "SLOB": "SLOB", "COB": "SLOB", "BOB": "BOB", "BLOB": "BOB",
    "EOG": "EOG", "ATO": "ATO",
}
FAMILY_OF_SECTION = {
    "Sideline out of Bounds": "SLOB", "SLOB": "SLOB", "Baseline out of Bounds": "BOB",
    "BLOB": "BOB", "After Time Out": "ATO", "End of Game": "EOG",
}

# A screen this far (ft) from anybody's path in its own diagram is usually set
# early, for a move drawn in the next one.
EARLY_SCREEN_FT = 6.0
# Two players this close (ft) could each own an arrow that starts between them.
SHARED_SPOT_FT = 5.0
# Drop the path of an arrow that never strays this far (ft) from a straight line.
STRAIGHT_FT = 1.0


@dataclass
class Play:
    id: str
    name: str
    family: str
    team: str
    season: str
    source_page: int
    diagrams: list[Diagram] = field(default_factory=list)
    pages: list[int] = field(default_factory=list)      # the page each diagram is on


# ---------------------------------------------------------------------------
# PDF -> plays
# ---------------------------------------------------------------------------

def _id_part(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _family(name: str, section: str) -> str:
    for word in re.findall(r"[A-Z]+", name.upper()):
        if word in FAMILY_IN_NAME:
            return FAMILY_IN_NAME[word]
    return FAMILY_OF_SECTION.get(section, "HC")


def _team(page_text: str, season: str) -> Optional[str]:
    """The team in the page header. Play names mention other teams ("21 Keep - Knicks")."""
    if season == "2022-23":
        return "LAL"
    lines = [line.strip() for line in page_text.splitlines() if line.strip()]
    header = lines[1] if len(lines) > 1 else ""
    return next((code for word, code in TEAMS.items() if word in header), None)


def read_plays(season: str) -> list[Play]:
    """Every play in one book. Diagrams that share a title on a page are the
    frames of one play. Only a "(3/4)" in the title carries a play to the next page:
    in the 2018-19 book the same title on the next page is a different play."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(BOOKS[season]))
    plays: list[Play] = []
    ids: set[str] = set()
    for i in range(len(doc)):
        page_text = doc[i].get_textpage().get_text_bounded()
        continued = {_id_part(t) for t, n in re.findall(r"^(.*?)\s*\(\s*(\d+)\s*/\s*\d+\s*\)", page_text, re.M) if int(n) > 1}
        started = {_id_part(t) for t, n in re.findall(r"^(.*?)\s*\(\s*(\d+)\s*/\s*\d+\s*\)", page_text, re.M) if int(n) == 1}
        here: dict[str, Play] = {}
        for d in parse_page(doc[i]):
            key = _id_part(d.title)
            if key not in here:
                last = next((p for p in reversed(plays[-8:]) if _id_part(p.name) == key), None)
                if last and key in continued - started and last.pages[-1] == i:
                    here[key] = last
                else:
                    team = _team(page_text, season)
                    play_id = f"{team.lower()}_{key}_{_id_part(season)}"
                    if play_id in ids:
                        play_id = f"{team.lower()}_{key}_p{i + 1}_{_id_part(season)}"
                    ids.add(play_id)
                    here[key] = Play(play_id, d.title, _family(d.title, d.subtitle), team, season, i + 1)
                    plays.append(here[key])
            here[key].diagrams.append(d)
            here[key].pages.append(i + 1)
    doc.close()
    corrections = yaml.safe_load(CORRECTIONS.read_text(encoding="utf-8")) or {}
    for play in plays:
        _use_neighbouring_evidence(play)
        _apply_corrections(play, corrections.get(play.id, {}))
    return plays


def _apply_corrections(play: Play, by_frame: dict[int, list[dict]]) -> None:
    for frame, fixes in by_frame.items():
        for fix in fixes:
            found = [m for m in order_marks(play.diagrams[frame - 1]) if say(m) == fix["was"]]
            if not found:
                raise SystemExit(f"{CORRECTIONS.name}: {play.id} frame {frame} no longer has {fix['was']!r}")
            if len(found) > 1 and "which" not in fix:
                raise SystemExit(f"{CORRECTIONS.name}: {play.id} frame {frame} has {fix['was']!r} "
                                 f"{len(found)} times; add which: 1 or which: 2")
            mark = found[fix.get("which", 1) - 1]
            mark.actor = fix.get("actor", mark.actor)
            mark.target = fix.get("target", mark.target)


# ---------------------------------------------------------------------------
# Who a screen or pass is for, using more than the one diagram
# ---------------------------------------------------------------------------

_CAPTION_SCREEN = re.compile(
    r"\b([1-5]) (?:then |also |now )?(?:sets?|setting) (?:an? |the )?(?:[\w'/&-]+ ){0,4}?"
    r"(?:ball|back|down|cross|flare|pin)? ?-?screens? for (?:the )?([1-5])\b", re.I)
_CAPTION_CUTS_OFF = re.compile(r"\b([1-5]) (?:[\w-]+ )?cuts off (?:of )?([1-5]) ?(?:&|and) ?([1-5])\b", re.I)


def _use_neighbouring_evidence(play: Play) -> None:
    for k, d in enumerate(play.diagrams):
        after = play.diagrams[k + 1] if k + 1 < len(play.diagrams) else None
        if after:
            _settle_shared_spots(d, after)
        _give_passes_to_the_ball_handler(d)
        for m in d.marks:
            if m.kind == "screen" and after and (m.target_gap_ft or 0) > EARLY_SCREEN_FT:
                m.target = _who_uses_the_screen_next(m, after) or m.target
        # The caption is the coach's own words, so it has the last say.
        for screener, freed in _CAPTION_SCREEN.findall(d.caption):
            screens = [m for m in d.marks if m.kind == "screen" and m.actor == int(screener)]
            if len(screens) == 1 and int(freed) != int(screener):
                screens[0].target = int(freed)
        for cutter, *screeners in _CAPTION_CUTS_OFF.findall(d.caption):
            if any(m.kind == "cut" and m.actor == int(cutter) for m in d.marks):
                for m in d.marks:
                    if m.kind == "screen" and str(m.actor) in screeners:
                        m.target = int(cutter)
        passes = [m for m in order_marks(d) if m.kind in ("pass", "handoff")]
        if after and after.ball_role and passes:
            last = passes[-1]
            if last.kind == "pass" and after.ball_role not in (last.actor, last.target):
                # Two players could be at the end of the pass. The one holding the
                # ball in the next diagram caught it.
                gap = min(dist(last.end, s) for s in _spots(d, after.ball_role))
                if gap < SHARED_SPOT_FT or (last.target_gap_ft or 0) > SHARED_SPOT_FT:
                    last.target = after.ball_role


def ends(d: Diagram) -> dict[int, Point]:
    """Where each player is when the diagram finishes."""
    where = dict(d.players)
    for m in order_marks(d):
        if m.kind in MOVES and m.actor in where:
            where[m.actor] = m.end
    return where


def _mismatch(d: Diagram, after: Diagram) -> float:
    """How badly two diagrams join up, in feet: the jumps players would have to make
    between their own arrows, plus from their last arrow to the next diagram.
    Each jump counts for at most 25 ft, so one redrawn player cannot dominate."""
    where, jumps = dict(d.players), 0.0
    for m in order_marks(d):
        if m.kind in MOVES and m.actor in where:
            jumps += min(25.0, dist(m.start, where[m.actor]))
            where[m.actor] = m.end
    return jumps + sum(min(25.0, dist(where[r], after.players[r])) for r in where if r in after.players)


def _settle_shared_spots(d: Diagram, after: Diagram) -> None:
    """Re-own arrows that start where two players are standing.

    At a handoff or a tight screen an arrow could belong to either player. The
    next diagram shows where each of them went, so keep whichever owner makes the
    two diagrams join up. Small gains are ignored: the books redraw players a few
    feet away all the time.
    """
    holders = {d.ball_role} | {m.target for m in d.marks if m.kind in ("pass", "handoff")}
    moves = [m for m in d.marks if m.kind in ("cut", "dribble")]
    for m in moves * 2:                                  # twice, because swaps come in pairs
        first = m.actor
        best = (_mismatch(d, after) - 12.0, first)
        for role in d.players:
            spots = [d.players[role]] + [o.end for o in d.marks if o.actor == role and o is not m and o.kind in MOVES]
            spots += [o.end for o in d.marks if o.kind == "handoff" and role in (o.actor, o.target)]
            if role == first or min(dist(m.start, s) for s in spots) > SHARED_SPOT_FT:
                continue
            if m.kind == "dribble" and role not in holders:
                continue
            m.actor = role
            best = min(best, (_mismatch(d, after), role))
        m.actor = best[1]


def _spots(d: Diagram, role: int) -> list[Point]:
    """Everywhere a player stands during the diagram."""
    return [d.players[role]] + [o.end for o in d.marks if o.actor == role and o.kind in MOVES]


def _give_passes_to_the_ball_handler(d: Diagram) -> None:
    """A pass drawn from beside two players belongs to the one with the ball."""
    holders = {d.ball_role} | {m.target for m in d.marks if m.kind in ("pass", "handoff")}
    for m in d.marks:
        if m.kind == "pass" and m.actor and min(dist(m.start, s) for s in _spots(d, m.actor)) > SHARED_SPOT_FT:
            # Settling a shared spot moved this player away from the pass.
            near = [(min(dist(m.start, s) for s in _spots(d, r)), r) for r in holders - {None, m.target}]
            gap, role = min(near, default=(99.0, m.actor))
            m.actor = role if gap < SHARED_SPOT_FT else m.actor
        if m.kind != "pass" or not d.ball_role or m.actor in holders - {m.target}:
            continue
        spots = _spots(d, d.ball_role)
        # Drawn from open space, or from where the ball handler dribbled to.
        if (m.actor_gap_ft or 0) > 8 or min(dist(m.start, s) for s in spots) < SHARED_SPOT_FT:
            wrong, m.actor = m.actor, d.ball_role
            if m.target == d.ball_role:
                m.target = wrong


def _who_uses_the_screen_next(screen: Mark, after: Diagram) -> Optional[int]:
    if screen.actor not in after.players or dist(after.players[screen.actor], screen.end) > 5:
        return None
    options = [
        (distance_to_path(screen.end, m.points), m.actor)
        for m in after.marks if m.kind in ("cut", "dribble") and m.actor != screen.actor
    ]
    gap, role = min(options, default=(99.0, None))
    return role if gap < 4 else None


# ---------------------------------------------------------------------------
# Order of events
# ---------------------------------------------------------------------------

MOVES = ("cut", "dribble", "screen")
_RANK = {"screen": 0, "cut": 1, "dribble": 2, "handoff": 3, "pass": 4}


def order_marks(d: Diagram) -> list[Mark]:
    """Put a diagram's marks in a sensible playing order.

    The page does not number its arrows. What must hold: a player finishes one
    arrow before starting the next from its end, passes before leaving the spot
    the pass is drawn from, does not dribble or pass before getting the ball, and
    a pass to the end of a cut waits for the cut.
    """
    left = list(d.marks)
    done: list[Mark] = []
    holder = d.ball_role
    where = dict(d.players)

    def blocked(m: Mark) -> bool:
        here = where.get(m.actor, m.start)
        moves = [o for o in left if o.actor == m.actor and o.kind in MOVES]
        gives = [o for o in left if o.actor == m.actor and o.kind in ("pass", "handoff")]
        if m.kind in MOVES:
            if m is not min(moves, key=lambda o: dist(o.start, here)):
                return True                              # another arrow of theirs comes first
            if holder == m.actor and any(dist(g.start, here) <= dist(g.start, m.end) for g in gives):
                return True                              # gives it up before moving off
            if any(o.kind == "handoff" and o.target == m.actor
                   and dist(m.start, o.end) < SHARED_SPOT_FT < dist(m.end, o.end) for o in left):
                return True                              # takes the handoff, then goes
        else:
            if any(dist(m.start, o.end) + 1 < dist(m.start, here) for o in moves if o.kind == "dribble"):
                return True                              # dribbles there, then gives it up
            if any(o.actor == m.target and o.kind in MOVES
                   and dist(o.end, m.end) < dist(where.get(m.target, o.start), m.end) for o in left):
                return True                              # waits for the receiver to arrive
        return m.kind in ("pass", "handoff", "dribble") and holder is not None and m.actor != holder

    while left:
        ready = [m for m in left if not blocked(m)]
        m = min(ready or left, key=lambda o: _RANK[o.kind])
        if m.kind in MOVES and m.actor:
            where[m.actor] = m.end
        if m.kind in ("pass", "handoff"):
            holder = m.target
        left.remove(m)
        done.append(m)
    return done


def ball_after(d: Diagram) -> Optional[int]:
    """Who has the ball when the diagram ends."""
    holder = d.ball_role
    for m in order_marks(d):
        if m.kind in ("pass", "handoff"):
            holder = m.target
    return holder


# ---------------------------------------------------------------------------
# Words for places and marks
# ---------------------------------------------------------------------------

def place(p: Point) -> str:
    """Name a spot on the floor. Left and right are as printed, basket at the top."""
    x, y = p
    side = "left" if y < 25 else "right"
    wide = abs(y - 25)
    if x > 94.5:
        return "the baseline, out of bounds"
    if wide > 25.5:
        return f"the {side} sideline, out of bounds"
    if dist(p, (88.75, 25)) < 4.5:
        return "the rim"
    if x >= 80 and wide > 17:
        return f"the {side} corner"
    if x >= 81:
        return f"the {side} short corner" if wide > 11 else f"the {side} block"
    if x >= 70 and wide <= 12:
        return "the free-throw line" if wide < 4 and x < 80 else f"the {side} elbow" if x < 78 else "the paint"
    if x < 53:
        return "half court"
    if wide <= 6:
        return "the top"
    return f"the {side} slot" if wide <= 13 and x < 70 else f"the {side} wing"


def say(m: Mark) -> str:
    if m.kind == "screen":
        return f"{m.actor} screens for {m.target} at {place(m.end)}"
    if m.kind == "cut":
        return f"{m.actor} cuts to {place(m.end)}"
    if m.kind == "dribble":
        return f"{m.actor} dribbles to {place(m.end)}"
    if m.kind == "handoff":
        return f"{m.actor} hands off to {m.target} at {place(m.end)}"
    return f"{m.actor} passes to {m.target} at {place(m.end)}"


# ---------------------------------------------------------------------------
# First guess at each player's Synergy action
# ---------------------------------------------------------------------------

def _inside(p: Point) -> bool:
    """True where a player finishes at the rim or in the post, not with a jump shot."""
    return any(word in place(p) for word in ("rim", "block", "paint", "short corner", "elbow", "free-throw"))


def suggest_actions(play: Play) -> dict[int, str]:
    """The Synergy action the arrows point to for each player.

    Two people following the same written rules agreed on only 80% of labels, and
    nearly every split was about these mechanical cases. Code settles them the same
    way every time; Claude then changes the ones the page or caption contradicts.
    The last real chance a player gets in the play decides.
    """
    chance: dict[int, Optional[str]] = dict.fromkeys(range(1, 6))
    early: list[Mark] = []                               # ball screens set for the next diagram
    for d in play.diagrams:
        marks = order_marks(d)
        dribbles = [m for m in marks if m.kind == "dribble"]
        screens = [m for m in marks if m.kind == "screen"]

        def on_the_ball(screen: Mark, dribble: Mark) -> bool:
            return screen.target == dribble.actor and distance_to_path(screen.end, dribble.points) < 7

        used = {id(b) for b in dribbles if any(on_the_ball(s, b) for s in screens + early)}
        ball_screens = {id(s) for s in screens if any(on_the_ball(s, b) for b in dribbles)}
        off_ball = {s.target for s in screens if id(s) not in ball_screens}
        for s in early:
            if any(on_the_ball(s, b) for b in dribbles):
                chance[s.actor] = "PRRollMan"
        early = [s for s in screens if id(s) not in ball_screens and s.target == ball_after(d)]
        moved: dict[int, Mark] = {}
        took: set[int] = set()                           # has just taken a handoff
        for m in marks:
            if m.kind == "screen":
                if id(m) in ball_screens:
                    chance[m.actor] = "PRRollMan"
            elif m.kind == "dribble":
                if id(m) in used:
                    chance[m.actor] = "PRBallHandler"
                elif m.actor in took:
                    chance[m.actor] = "Handoff"
                elif dist(m.end, (88.75, 25)) < 14:
                    chance[m.actor] = "Isolation"
            elif m.kind == "handoff":
                chance[m.actor], chance[m.target] = "PRRollMan", "Handoff"
                took.add(m.target)
            elif m.kind == "cut":
                own = [o.end for o in marks if o.actor == m.actor and o.kind in ("screen", "handoff")]
                rolling = any(dist(m.start, e) < SHARED_SPOT_FT for e in own)
                if rolling and chance[m.actor] == "PRRollMan":
                    pass
                elif m.actor in off_ball:
                    chance[m.actor] = "Cut" if _inside(m.end) and m.end[0] > 80 else "OffScreen"
                elif dist(m.end, (88.75, 25)) < 9:
                    chance[m.actor] = "Cut"
            elif m.kind == "pass":
                # Fed on the block: standing there already, or after crossing the lane.
                spot = moved[m.target].end if m.target in moved else d.players[m.target]
                if spot[0] > 78 and _inside(spot) and place(spot) != "the rim" and d.players[m.target][0] > 76:
                    chance[m.target] = "Postup"
            if m.kind in MOVES:
                moved[m.actor] = m
    last = play.diagrams[-1]
    if not last.marks and last.ball_role:                # the page ends by isolating somebody
        spot = last.players[last.ball_role]
        chance[last.ball_role] = "Postup" if spot[0] > 78 and _inside(spot) else "Isolation"
    finish = ends(last)
    return {r: chance[r] or ("Cut" if _inside(finish[r]) else "Spotup") for r in range(1, 6)}


# ---------------------------------------------------------------------------
# Play -> YAML
# ---------------------------------------------------------------------------

def _round(p: Point) -> tuple[float, float]:
    return round(p[0], 1), round(p[1], 1)


def _simplify(points: list[Point]) -> list[Point]:
    """Fewest points that keep the shape within STRAIGHT_FT (Douglas-Peucker)."""
    if len(points) < 3:
        return points
    gaps = [distance_to_path(p, [points[0], points[-1]]) for p in points[1:-1]]
    worst = max(range(len(gaps)), key=gaps.__getitem__)
    if gaps[worst] <= STRAIGHT_FT:
        return [points[0], points[-1]]
    return _simplify(points[:worst + 2])[:-1] + _simplify(points[worst + 1:])


def _action(m: Mark) -> dict:
    out: dict = {"actor_role": m.actor, "type": KIND_TO_ACTION[m.kind]}
    if m.kind in ("screen", "pass", "handoff"):
        out["target_role"] = m.target
    centre = ((m.start[0] + m.end[0]) / 2, (m.start[1] + m.end[1]) / 2)
    out["to_x"], out["to_y"] = _round(centre if m.kind == "handoff" else m.end)
    bends = _simplify(m.points)[1:-1] if m.kind != "handoff" else []
    if bends:
        out["via"] = [list(_round(p)) for p in bends]
    return out


def frames_of(play: Play) -> list[dict]:
    frames = []
    for n, d in enumerate(play.diagrams, 1):
        marks = order_marks(d)
        words = "; ".join(say(m) for m in marks) or "The set-up this leads to."
        frame = {
            "frame": n,
            "description": d.caption or words[0].upper() + words[1:],
            "players": [dict(zip(("role", "x", "y"), (r, *_round(d.players[r])))) for r in sorted(d.players)],
            "actions": [_action(m) for m in marks],
        }
        if d.ball_role:
            frame["ball"] = d.ball_role
        frames.append(frame)
    return frames


class _Flow(dict):
    """A mapping written on one line, so a player or action is one line in a diff."""


yaml.SafeDumper.add_representer(
    _Flow, lambda dumper, data: dumper.represent_mapping("tag:yaml.org,2002:map", data.items(), flow_style=True))


def to_yaml(play: dict) -> str:
    out = dict(play)
    out["frames"] = [
        {**f, "players": [_Flow(p) for p in f["players"]], "actions": [_Flow(a) for a in f["actions"]]}
        for f in play["frames"]
    ]
    return yaml.safe_dump(out, sort_keys=False, allow_unicode=True, width=110)


# ---------------------------------------------------------------------------
# Meaning: check what Claude wrote
# ---------------------------------------------------------------------------

def check_meaning(meaning: dict) -> list[str]:
    """Problems with one play's answer. An empty list means it can be used."""
    problems = []
    roles = meaning.get("roles")
    if not isinstance(roles, list) or len(roles) != 5:
        problems.append("roles must list all five players in order")
    else:
        for n, item in enumerate(roles, 1):
            if not isinstance(item, list) or len(item) != 2 or item[0] not in SYNERGY_PLAY_TYPES or not item[1]:
                problems.append(f"role {n} must be [Synergy action, description], got {item!r}")
    shooters = meaning.get("shooters")
    if not isinstance(shooters, list) or not 1 <= len(shooters) <= 3 \
            or len(set(shooters)) != len(shooters) or not set(shooters) <= {1, 2, 3, 4, 5}:
        problems.append(f"shooters must be one to three different roles, got {shooters!r}")
    if not isinstance(meaning.get("description"), str) or len(meaning["description"]) < 20:
        problems.append("description is missing or too short")
    return problems


def _meaning_from_yaml(old: dict) -> dict:
    return {
        "description": old["description"], "shooters": old["shooters"],
        "roles": [[old["roles"][r]["primary_action"], old["roles"][r]["description"]] for r in range(1, 6)],
    }


def assemble(play: Play, meaning: dict) -> dict:
    return {
        "id": play.id, "name": play.name, "family": play.family, "team": play.team,
        "season": play.season, "source_page": play.source_page,
        "description": meaning["description"].strip(),
        "roles": {
            n: {"primary_action": action, "description": text}
            for n, (action, text) in enumerate(meaning["roles"], 1)
        },
        "shooters": meaning["shooters"],
        "frames": frames_of(play),
    }


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def as_text(play: Play) -> str:
    """One play the way Claude sees it: exact, short and in words."""
    lines = [f"## {play.id}", f'"{play.name}" | {play.team} | {play.family} | page {play.source_page}']
    for n, d in enumerate(play.diagrams, 1):
        spots = ", ".join(f"{r} {place(p).replace('the ', '')}" for r, p in sorted(d.players.items()))
        lines.append(f"frame {n}: ball {d.ball_role or '?'} | {spots}")
        lines += [f"  - {say(m)}" for m in order_marks(d)]
        if d.caption:
            lines.append(f"  caption: {d.caption}")
    lines.append("guess: " + ", ".join(f"{r} {a}" for r, a in suggest_actions(play).items()))
    return "\n".join(lines)


def export(out: pathlib.Path, per_batch: int) -> None:
    """Write text and page pictures for Claude to read."""
    import pypdfium2 as pdfium
    from PIL import Image, ImageDraw

    (out / "answers").mkdir(parents=True, exist_ok=True)
    plays = [p for season in BOOKS for p in read_plays(season)]
    docs = {season: pdfium.PdfDocument(str(path)) for season, path in BOOKS.items()}
    batches = [plays[i:i + per_batch] for i in range(0, len(plays), per_batch)]
    for n, batch in enumerate(batches, 1):
        (out / f"batch_{n:02d}.txt").write_text("\n\n".join(as_text(p) for p in batch) + "\n", encoding="utf-8")
        pictures = []
        for season, page in dict.fromkeys((p.season, page) for p in batch for page in p.pages):
            picture = docs[season][page - 1].render(scale=0.75).to_pil().convert("RGB")
            ink = Image.eval(picture.convert("L"), lambda v: 255 - v).crop((0, 0, picture.width, picture.height - 50)).getbbox()
            picture = picture.crop((0, 40, picture.width, ink[3] + 6))
            ImageDraw.Draw(picture).text((4, 2), f"page {page}", fill="red")
            pictures.append(picture)
        for part, start in enumerate(range(0, len(pictures), 8), 1):
            _sheet(pictures[start:start + 8]).save(out / f"batch_{n:02d}_{part}.png")
    logger.info("%d plays in %d batches written to %s", len(plays), len(batches), out)


def _sheet(pictures: list):
    from PIL import Image

    rows = [pictures[i:i + 4] for i in range(0, len(pictures), 4)]
    sheet = Image.new("RGB", (max(sum(p.width for p in r) for r in rows), sum(max(p.height for p in r) for r in rows)), "white")
    y = 0
    for row in rows:
        x = 0
        for p in row:
            sheet.paste(p, (x, y))
            x += p.width
        y += max(p.height for p in row)
    return sheet


def build(answers: Optional[pathlib.Path], plays_dir: pathlib.Path = PLAYS_DIR) -> Counter:
    """Write one YAML per play. Nothing is written unless every play is usable."""
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    old_files = [p for p in plays_dir.rglob("*.yaml") if not p.name.startswith("_")]
    if answers:
        meanings = {}
        for path in sorted(answers.glob("*.json")):
            meanings.update(json.loads(path.read_text(encoding="utf-8")))
    else:
        old = [yaml.load(p.read_text(encoding="utf-8"), Loader=loader) for p in old_files]
        meanings = {p["id"]: _meaning_from_yaml(p) for p in old}

    ready, problems = [], []
    for play in (p for season in BOOKS for p in read_plays(season)):
        if play.id not in meanings:
            problems.append(f"{play.id}: no meaning written yet")
            continue
        wrong = check_meaning(meanings[play.id])
        if not wrong:
            ready.append(assemble(play, meanings[play.id]))
            wrong = validate_play(ready[-1], pathlib.Path(play.id))
        problems += [f"{play.id}: {w}" for w in wrong]
    if problems:
        raise SystemExit("Nothing written.\n  " + "\n  ".join(problems[:40]) + f"\n{len(problems)} problem(s)")

    wanted = {plays_dir / p["team"].lower() / f"{p['id']}.yaml": p for p in ready}
    for path, play in wanted.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(to_yaml(play), encoding="utf-8")
    # A renamed play must not leave its old file behind to be loaded twice.
    stale = [p for p in old_files if p not in wanted]
    for path in stale:
        path.unlink()
    logger.info("%d plays written, %d old files removed", len(wanted), len(stale))
    return Counter(p["team"] for p in ready)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the play library from the playbook PDFs")
    sub = ap.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export", help="write batches for Claude to read")
    e.add_argument("--out", type=pathlib.Path, required=True)
    e.add_argument("--per-batch", type=int, default=20)
    b = sub.add_parser("build", help="write plays/<team>/<id>.yaml")
    b.add_argument("--answers", type=pathlib.Path, help="Claude's answers; leave out to keep the meaning already in plays/")
    args = ap.parse_args()
    if args.command == "export":
        export(args.out, args.per_batch)
    else:
        build(args.answers)


if __name__ == "__main__":
    main()
