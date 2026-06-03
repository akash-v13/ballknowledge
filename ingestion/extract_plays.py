"""
ingestion/extract_plays.py — Multimodal extraction of NBA play diagrams from PDF.

Reads a playbook PDF, renders each page to PNG, sends it to Claude Opus 4.7
with a prompt-cached system prompt + few-shot examples, parses the response
into our existing Play YAML schema (validated by `ingestion.load_plays`),
and writes one YAML file per play to plays/<team>/<id>.yaml.

Cost shape (Opus 4.7, with caching):
  Page 1:           ~4500 input tokens (uncached) + ~700 output ≈ $0.04
  Pages 2..N:       ~3000 cached + ~1500 fresh + ~700 output    ≈ $0.027
  1000 pages:       ~$30 total

Run:
    export ANTHROPIC_API_KEY=...
    python -m ingestion.extract_plays --pdf playbook.pdf
    python -m ingestion.extract_plays --pdf playbook.pdf --pages 1-50    # subset
    python -m ingestion.extract_plays --pdf playbook.pdf --resume         # skip done

Then:
    python -m ingestion.load_plays                # validate + load to DB
"""

import argparse
import base64
import io
import json
import logging
import os
import pathlib
import re
import sys
import time
from typing import Optional

import yaml
from pydantic import BaseModel, Field

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from ingestion.load_plays import validate_play

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

PLAYS_DIR        = pathlib.Path(__file__).parent.parent / "plays"
EXTRACT_LOG_DIR  = PLAYS_DIR / ".extraction"   # raw model responses for debugging
TAXONOMY_PATH    = PLAYS_DIR / "_taxonomy.yaml"  # rendered into SYSTEM_PROMPT below

# Opus 4.7 pricing (per million tokens) — for in-line cost reporting only.
PRICE_INPUT_PER_MTOK       = 5.00
PRICE_CACHE_WRITE_PER_MTOK = 6.25   # 1.25× input
PRICE_CACHE_READ_PER_MTOK  = 0.50   # 0.10× input
PRICE_OUTPUT_PER_MTOK      = 25.00


# ---------------------------------------------------------------------------
# Pydantic schema (the model's structured output)
# ---------------------------------------------------------------------------

class PlayerPosition(BaseModel):
    role: int = Field(..., description="Offensive role 1-5")
    x:    float
    y:    float


class FrameAction(BaseModel):
    actor_role:  int  = Field(..., description="The role doing the action")
    type:        str  = Field(
        ..., description="One of: cut, dribble_to, pass_to_role, handoff_to, screen_for"
    )
    to_x:        Optional[float] = None
    to_y:        Optional[float] = None
    target_role: Optional[int]   = None


class PlayFrame(BaseModel):
    frame:       int
    description: str
    players:     list[PlayerPosition] = Field(..., description="All 5 roles required")
    actions:     list[FrameAction]    = Field(default_factory=list)


class RoleInfo(BaseModel):
    primary_action: str = Field(
        ...,
        description=(
            "Synergy taxonomy: Spotup / OffScreen / Cut / PRBallHandler / PRRollMan "
            "/ Postup / Handoff / Isolation / Transition / OffRebound"
        ),
    )
    description:    str


class ExtractedPlay(BaseModel):
    """One play. Roles are positional (index 0 = role 1)."""
    name:         str  = Field(..., description="Play name from page banner, e.g. 'BOB - 3 Weak'")
    family:       str  = Field(..., description="BOB / SLOB / HC / ATO / EOG / PRESS")
    team:         str  = Field(..., description="3-letter NBA abbreviation, e.g. 'ATL'")
    season:       str  = Field(..., description="e.g. '2018-19'")
    description:  str  = Field("", description="One-line summary; quote the page's caption when present")
    roles:        list[RoleInfo] = Field(
        default_factory=list, description="Exactly 5 roles in order 1..5"
    )
    shooters:     list[int]  = Field(
        default_factory=list, description="Shooter role numbers in priority order"
    )
    frames:       list[PlayFrame] = Field(default_factory=list)


class ExtractedPage(BaseModel):
    """One page of the playbook. Contains 0 plays (title/TOC/blank), 1 play
    (typical 2018-19 layout), or many plays (Lakers-style pages with multiple
    diagrams)."""
    plays: list[ExtractedPlay] = Field(
        default_factory=list,
        description=(
            "All plays on this page. Empty list for title pages, tables of "
            "contents, section headers, blank pages, or anything that isn't a "
            "play diagram."
        ),
    )


# ---------------------------------------------------------------------------
# Glossary renderer — converts plays/_taxonomy.yaml into prose for the prompt
# ---------------------------------------------------------------------------

def _render_glossary(taxonomy_path: pathlib.Path = TAXONOMY_PATH) -> str:
    """Read the structured taxonomy YAML and emit the prose block that gets
    spliced into SYSTEM_PROMPT. Single source of truth for the glossary."""
    with open(taxonomy_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)

    blocks: list[str] = []
    for prim in data["primitives"]:
        head = prim["name"].upper()
        aliases = prim.get("aliases") or []
        if aliases:
            quoted = ", ".join(f'"{a}"' for a in aliases)
            head += f"  (also: {quoted})"

        body_lines = [head]
        for line in prim["description"].strip().split("\n"):
            body_lines.append(f"  {line}")

        pa = prim.get("primary_actions") or {}
        if pa:
            assigns = "; ".join(f"{role} = {action}" for role, action in pa.items())
            body_lines.append(f"  primary_action: {assigns}")

        actions = prim.get("actions") or []
        if actions:
            body_lines.append(f"  Actions: {', '.join(actions)}")

        blocks.append("\n".join(body_lines))

    return "\n\n".join(blocks)


_GLOSSARY = _render_glossary()


# ---------------------------------------------------------------------------
# System prompt — cached across every page-extraction call
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_TEMPLATE = """You are extracting basketball play diagrams from an NBA team playbook page.

A page may contain ZERO, ONE, or MANY named plays:
- Zero plays: title page, table of contents, section divider, blank page, or any page that's not a play diagram. Output `plays: []`.
- One play: most common in older books (2018-19 Atlanta Hawks style). The page has one play title with 1–3 progression frames.
- Many plays: Lakers-style books often pack 2–6 distinct plays per page, each with their own diagram and caption. Each gets its OWN entry in `plays[]`.

# Page layout (varies by team/year)
- Banner at top: section / family (e.g. "Baseline out of Bounds", "Half Court Sets", "After Time Out", "4-Out 1-In Flow Offense", "Special Teams")
- Sub-header: team name and head coach when present (e.g. "Atlanta Hawks (Lloyd Pierce)")
- Title above each diagram: the play name (e.g. "BOB - 3 Weak", "Horns Clearout", "Snap Stagger")
- TEXT CAPTION below each diagram in some books (Lakers): plain-English description of the action — see "Text-as-ground-truth" below
- Court diagrams: 2D top-down view, basket at TOP of the diagram

# Multi-frame plays
Some plays span multiple diagrams labeled like "(1/2)" and "(2/2)" or "(1/3)" / "(2/3)" / "(3/3)" in the title. When you see this on a SINGLE PAGE:
- Combine into ONE `ExtractedPlay` entry with all frames in order
- Strip the "(N/M)" suffix from the play name
- Use the diagram order to assign frame numbers 1, 2, 3, ...
If the play continues onto the NEXT page, output what you can see and we'll merge later.

# Family mapping (from banner text)
- "Baseline out of Bounds"  → BOB
- "Sideline out of Bounds"  → SLOB
- "Half Court Sets"          → HC
- "After Time Out"           → ATO
- "End of Game"              → EOG
- "Press Break"              → PRESS

# Team abbreviation
3-letter NBA code from the team name in the sub-header. Atlanta Hawks → ATL, Boston Celtics → BOS, etc.

# Court coordinates
The diagram's basket is at the TOP. In our coordinate system:
- x ∈ [47, 94], with x=94 = baseline (basket end), x=47 = half-court line
- y ∈ [0, 50], with y=25 = middle of the court
- y=0 corresponds to one sideline, y=50 to the other
- Common positions:
  · Inbounder on the baseline: x≈94, y depends on side
  · Top of key: (78, 25)
  · Free-throw line / elbow: (75, 22) and (75, 28)
  · Wing: (75, 10) or (75, 40)
  · Corner: (92, 5) or (92, 45)
  · Post / block: (88, 17) or (88, 33)
- Translate the diagram's vertical axis (top-to-bottom) to OUR x-axis (94 down to 47).
- Translate the diagram's horizontal axis (left-to-right) to OUR y-axis (0 to 50). Pick the orientation that puts the inbounder near the baseline (x≈94) and ball-handlers near the top of the key.

# Text-as-ground-truth (use the caption when present)
Some pages — especially modern Lakers-style books — include a plain-English
caption directly below each diagram. Examples:
  - "5 sets a dummy down screen for 3."
  - "4 executes a dribble handoff with the corner player."
  - "3 sets a ghost screen for the ball handler, popping towards the open wing."

When a caption is present, treat it as AUTHORITATIVE:
- It tells you exactly which player screens, cuts, passes, hands off
- Use it to assign actor_role / target_role on every action
- Use it as the play's `description` field (quote it, condensed if long)
- If the caption disagrees with your reading of the diagram, the caption wins
- If multiple sentences describe sequential actions, output them in order

# Diagram notation (for pages without captions, or to verify against captions)
- Numbered circles (1-5): offensive players
- Solid arrow: player movement (cut, drive)
- Dashed arrow: pass between players
- Squiggly arrow: dribble
- Short perpendicular line / "T" mark: a screen being set

# Screener vs cutter — DISAMBIGUATE CAREFULLY
Many plays have a screen action where two players are close together. The most
common error is flipping the screener and the cutter. Resolve it with these rules:

1. The SCREENER is the player whose number is at the location of the short
   perpendicular line / "T" mark. The screener is essentially STATIONARY when
   the screen is being set — they may have a small repositioning arrow but they
   do not have the long curved cutting path.
2. The CUTTER is the player whose CURVED ARROW LEADS THROUGH OR PAST the
   screen mark. The cutter is the one moving — their arrow is the long one that
   ends near the basket, the elbow, the corner, etc.
3. In the JSON output, the action is `{actor_role: <SCREENER>, type: screen_for, target_role: <CUTTER>}`.
   Followed by `{actor_role: <CUTTER>, type: cut, to_x, to_y}`.
4. If you find yourself writing `{actor_role: A, type: screen_for, target_role: B}`
   while A has a long curved arrow and B has only the screen mark — STOP.
   You have flipped them. Swap A and B.

# Play-name parsing convention (use as a tiebreaker)
NBA play names often encode WHICH ROLE INITIATES the action:
- "BOB - 3 Weak" / "BOB - 5 High" / "Pin Down 4" → the named number is the
  INITIATOR, which in baseline-OOB and pin-down sets is typically the SCREENER,
  not the cutter.
- "Floppy 5" / "Stagger 3" → the named number is the screen TARGET (the cutter
  coming off the screens).
- "Horns 4" / "Elbow 5" → the named number is in the high-post setup spot.

If your role-action assignment doesn't match the play-name convention, treat
that as a strong signal you have the screener/cutter flipped — re-read the
diagram and verify.

# Synergy action taxonomy (use EXACTLY these strings)
Each role's primary_action must be one of:

- Spotup        — catch-and-shoot, stationary shooter, weak-side spacer
- OffScreen     — cuts off a screen (curl, fade, flare)
- Cut           — backdoor / baseline / basket cut for layup
- PRBallHandler — ball-handler in a pick-and-roll, attacks off the screen
- PRRollMan     — the screener in a P&R, then rolls or pops
- Postup        — posts up on the block
- Handoff       — gives or receives a dribble handoff
- Isolation     — 1-on-1 attack
- Transition    — fast break / early offense
- OffRebound    — crashes the offensive glass for putback

Mapping guidance:
- Player who SETS a screen and dives/pops → PRRollMan (even if it's an off-ball screen)
- Player who CUTS off a screen for a jumper → OffScreen
- Player who initiates with the ball, attacks off a ball screen → PRBallHandler
- Pure baseline / backdoor cut for a layup → Cut
- Inbounder who returns to the perimeter → Spotup
- Stationary spacers in corners or wings → Spotup

# Frame actions (the `actions` list per frame)
Each entry describes what happens DURING that frame, with `actor_role` being the player doing the action:
- `cut`           — player moves to (to_x, to_y)
- `dribble_to`    — ball-handler dribbles to (to_x, to_y)
- `pass_to_role`  — actor passes to target_role (no to_x/to_y needed)
- `handoff_to`    — actor hands off to target_role
- `screen_for`    — actor sets a screen for target_role

# Shooters list
List the role numbers in PRIORITY ORDER of who is most likely to take the shot. The first entry is the primary scoring option. Usually 2-3 entries.

# When the page isn't a play
If the page is a title page, table of contents, blank, or otherwise NOT a play diagram, return `plays: []`. Don't fabricate plays.

# Common play patterns (priors for unfamiliar play names)
When a play title contains one of these primitives, expect the matching action
structure. Treat this as a STRONG PRIOR — it tells you which player does which
job, what `screen_for` / `cut` / `handoff_to` actions to emit, and which role
deserves which Synergy action. If the diagram or a caption clearly contradicts
the prior, the diagram/caption wins; otherwise default to the pattern.

__GLOSSARY_BODY__

# Worked example 1 — 2018-19 style page with no caption (read visual cues only)

Page banner: "Baseline out of Bounds" (so family = BOB).
Team: "Atlanta Hawks (Lloyd Pierce)" → ATL.
Play title above each frame: "BOB - 3 Weak".
Two frames are shown. NO text caption beneath the diagrams (the 2018-19 book doesn't have them).

Frame 1 visual cues:
- Player 1 stands on the baseline (top of diagram) holding the ball — INBOUNDER.
- Player 3 is INSIDE THE LANE, near the dotted FT-line area, with a small
  PERPENDICULAR LINE / "T" MARK at their position. That mark means 3 is
  setting a SCREEN. 3 is essentially stationary.
- Player 4 starts BELOW 3 (closer to the baseline) and has a LONG CURVED ARROW
  pointing UP THROUGH the lane, past where 3 is standing, toward the FT-line
  area. That arrow means 4 is the CUTTER going OFF 3's screen.
- Player 2 is in the lane area on the strong side with a baseline cut arrow
  going to the weak-side corner — a primary scoring option.
- Player 5 is positioned as a strong-side spacer, no movement arrow.

Apply the play-name convention check: "BOB - 3 Weak" → role 3 initiates, which
in BOB plays typically means 3 is the SCREENER (not the cutter). The visual
cues above match: 3 has the screen mark, 4 has the cutting arrow.

Frame 2: 1 passes to 2 in the weak-side corner (dashed arrow). 4 has cut up
through to the FT line. 3 has slipped the screen toward the basket.

Correct output for this page (one entry in `plays[]`):

  plays:
    - name: "BOB - 3 Weak"
      family: BOB
      team: ATL
      season: "2018-19"
      description: "Baseline OOB: 3 sets a cross-screen for 4 to cut to the elbow; meanwhile 2 cuts baseline to the weak-side corner as the primary inbound option."
      roles:
        - {primary_action: Spotup,     description: "Inbounder; pops to weak-side perimeter after the inbound"}
        - {primary_action: Cut,         description: "Baseline cut to weak-side corner; primary scoring option"}
        - {primary_action: PRRollMan,   description: "Sets cross-screen for 4 inside the paint, then slips toward the rim"}
        - {primary_action: OffScreen,   description: "Cuts off 3's screen up to the elbow / FT-line area"}
        - {primary_action: Spotup,      description: "Strong-side spacer / outlet"}
      shooters: [2, 4, 3]
      frames:
        - frame: 1
          description: "Setup; 3 screens for 4 cutting up; 2 cuts baseline to weak-side corner"
          players:
            - {role: 1, x: 94, y: 32}
            - {role: 2, x: 84, y: 30}
            - {role: 3, x: 80, y: 25}
            - {role: 4, x: 76, y: 22}
            - {role: 5, x: 84, y: 20}
          actions:
            - {actor_role: 3, type: screen_for, target_role: 4}
            - {actor_role: 4, type: cut,        to_x: 80, to_y: 25}
            - {actor_role: 2, type: cut,        to_x: 90, to_y: 5}
        - frame: 2
          description: "Inbound pass to 2 in corner"
          players:
            - {role: 1, x: 94, y: 32}
            - {role: 2, x: 90, y: 5}
            - {role: 3, x: 86, y: 25}
            - {role: 4, x: 80, y: 25}
            - {role: 5, x: 92, y: 25}
          actions:
            - {actor_role: 1, type: pass_to_role, target_role: 2}

Note how the action `{actor_role: 3, type: screen_for, target_role: 4}` matches
the visual cues (3 has the T mark, 4 has the cutting arrow) AND the play-name
convention (3 is the named initiator, screening for 4). The whole play sits
inside the page-level `plays:` list.

# Worked example 2 — Lakers-style page with caption (use the caption verbatim)

Page banner: "2022-23 Lakers Playbook / Half Court Sets"
Title above diagram: "Horns Clearout (1/1)" → strip "(1/1)" suffix; play name is "Horns Clearout".
Sub-banner under title: "Horns" (a play family / set name within the team's terminology).
Single diagram. Players 4 and 3 in the corners (top of diagram = baseline).
Players 2 and 5 at the elbows. Player 1 at top of key with the ball.
Movement arrows: 1 dribbles up to attack. 2 has an arrow toward the weak-side
wing. 5 has a screen mark and a small action toward 3.

Caption below the diagram (treat as ground truth):
- "2 clears to the weak side wing."
- "5 sets a dummy down screen for 3."
- "1 looks to attack 1v1."

Correct output for this page (one entry in `plays[]`):

  plays:
    - name: "Horns Clearout"
      family: HC
      team: LAL
      season: "2022-23"
      description: "1 attacks 1v1 while 2 clears to the weak-side wing and 5 sets a dummy down screen for 3."
      roles:
        - {primary_action: Isolation,   description: "Attacks 1v1 from the top of the key"}
        - {primary_action: Cut,          description: "Clears from the elbow to the weak-side wing"}
        - {primary_action: Spotup,      description: "Decoy target of 5's dummy down screen; spaces the strong-side corner"}
        - {primary_action: Spotup,      description: "Weak-side corner spacer"}
        - {primary_action: PRRollMan,    description: "Sets a dummy down screen for 3 (decoy action)"}
      shooters: [1, 3, 4]
      frames:
        - frame: 1
          description: "1 attacks; 2 clears weak side; 5 dummy-screens for 3"
          players:
            - {role: 1, x: 65, y: 25}
            - {role: 2, x: 80, y: 28}
            - {role: 3, x: 90, y: 45}
            - {role: 4, x: 90, y: 5}
            - {role: 5, x: 80, y: 22}
          actions:
            - {actor_role: 1, type: dribble_to,  to_x: 75, to_y: 25}
            - {actor_role: 5, type: screen_for,  target_role: 3}
            - {actor_role: 2, type: cut,         to_x: 75, to_y: 40}

Notice three things this example demonstrates:
1. The caption is quoted (condensed) into the `description` field.
2. Every action in the caption maps to one entry in `frame.actions`.
3. The "(1/1)" suffix is stripped from the play name.

# Worked example 3 — Lakers-style page with TWO different plays

If a page has two distinct plays — e.g. "Horns Clearout" and "Horns DHO Touch
Stack Up (1/2)" + "Horns DHO Touch Stack Up (2/2)" all on the same page —
output them as TWO entries in `plays[]`:

  plays:
    - name: "Horns Clearout"        # single-frame play
      ... (one frame)
    - name: "Horns DHO Touch Stack Up"   # multi-frame play; (1/2) and (2/2) merged
      frames:
        - frame: 1                  # from the (1/2) diagram
          ...
        - frame: 2                  # from the (2/2) diagram
          ...

# Final reminders
- Output the FULL `ExtractedPage` object containing a `plays` list (0, 1, or many entries).
- For each play: include every role 1-5 in every frame's `players` list — never omit a role.
- Coordinates are estimates: precise pixel-perfection isn't required, but RELATIVE positions must match the diagram (corners near baselines, top-of-key away from baseline).
- For empty pages (TOC, title, blank), simply return `plays: []`.
"""


# Splice the structured glossary in. SYSTEM_PROMPT is what every API call uses.
SYSTEM_PROMPT = SYSTEM_PROMPT_TEMPLATE.replace("__GLOSSARY_BODY__", _GLOSSARY)


# ---------------------------------------------------------------------------
# Anthropic call
# ---------------------------------------------------------------------------

def _build_user_message(page_image_b64: str, page_number: int) -> dict:
    return {
        "role": "user",
        "content": [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": page_image_b64,
                },
            },
            {
                "type": "text",
                "text": (
                    f"Extract the play on this page. Page number: {page_number}. "
                    f"Season: 2018-19. Output the structured object."
                ),
            },
        ],
    }


def extract_one_page(
    client,
    page_image_b64: str,
    page_number: int,
    model: str = "claude-opus-4-7",
    max_tokens: int = 8000,
) -> tuple[ExtractedPage, dict]:
    """
    Send one page image to Claude. Returns (parsed_page, usage_dict). The
    parsed_page may contain 0 plays (TOC/title), 1 play (typical 2018-19),
    or many (Lakers).

    `max_tokens` defaults to 8000 since multi-play pages can produce 6+ plays
    that need to fit in the output.
    """
    response = client.messages.parse(
        model=model,
        max_tokens=max_tokens,
        # Block-level cache_control: caches the system prompt across every
        # page call. Top-level `cache_control` is only on messages.create();
        # parse() needs the explicit typed block form.
        system=[
            {
                "type":          "text",
                "text":          SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[_build_user_message(page_image_b64, page_number)],
        output_format=ExtractedPage,
    )

    usage = {
        "input_tokens":               response.usage.input_tokens,
        "cache_creation_input_tokens": getattr(response.usage, "cache_creation_input_tokens", 0) or 0,
        "cache_read_input_tokens":     getattr(response.usage, "cache_read_input_tokens", 0) or 0,
        "output_tokens":               response.usage.output_tokens,
    }
    return response.parsed_output, usage


# ---------------------------------------------------------------------------
# Conversion: ExtractedPlay → existing Play YAML schema
# ---------------------------------------------------------------------------

_FRAME_SUFFIX_RE = re.compile(r"\s*\(\s*\d+\s*/\s*\d+\s*\)\s*$")


def _strip_frame_suffix(name: str) -> str:
    """'Horns DHO Touch Stack Up (1/2)' → 'Horns DHO Touch Stack Up'."""
    return _FRAME_SUFFIX_RE.sub("", name).strip()


def _slugify(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")


def to_play_yaml_dict(extracted: ExtractedPlay, source_page: int) -> dict:
    """Translate the model's positional roles into the role-keyed dict format
    expected by `ingestion.load_plays.validate_play`."""
    canonical_name = _strip_frame_suffix(extracted.name)
    return {
        "id":           f"{extracted.team.lower()}_{_slugify(canonical_name)}_{extracted.season.replace('-', '_')}",
        "name":         canonical_name,
        "family":       extracted.family,
        "team":         extracted.team,
        "season":       extracted.season,
        "source_page":  source_page,
        "description":  extracted.description,
        "roles": {
            i + 1: {
                "primary_action": r.primary_action,
                "description":    r.description,
            }
            for i, r in enumerate(extracted.roles)
        },
        "shooters": list(extracted.shooters),
        "frames": [
            {
                "frame":       f.frame,
                "description": f.description,
                "players": [
                    {"role": p.role, "x": p.x, "y": p.y} for p in f.players
                ],
                "actions": [
                    {k: v for k, v in {
                        "actor_role":  a.actor_role,
                        "type":        a.type,
                        "to_x":        a.to_x,
                        "to_y":        a.to_y,
                        "target_role": a.target_role,
                    }.items() if v is not None}
                    for a in f.actions
                ],
            }
            for f in extracted.frames
        ],
    }


# ---------------------------------------------------------------------------
# PDF rendering
# ---------------------------------------------------------------------------

def render_pdf_page(pdf_path: pathlib.Path, page_index_zero_based: int, dpi: int = 150) -> bytes:
    """Render one PDF page to a PNG byte string."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        page  = doc[page_index_zero_based]
        scale = dpi / 72.0
        pil   = page.render(scale=scale).to_pil()
        buf   = io.BytesIO()
        pil.save(buf, format="PNG", optimize=True)
        return buf.getvalue()
    finally:
        doc.close()


def page_count(pdf_path: pathlib.Path) -> int:
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        return len(doc)
    finally:
        doc.close()


# ---------------------------------------------------------------------------
# Output paths + resume
# ---------------------------------------------------------------------------

def output_path(team: str, play_yaml: dict) -> pathlib.Path:
    return PLAYS_DIR / team.lower() / f"{play_yaml['id']}.yaml"


def already_extracted(page_number: int) -> bool:
    """Check the per-page raw log directory — fast resume signal."""
    return (EXTRACT_LOG_DIR / f"page_{page_number:04d}.json").exists()


def write_outputs(
    page: ExtractedPage,
    page_number: int,
    raw_response: dict,
) -> tuple[list[pathlib.Path], list[str]]:
    """
    Write the raw JSON log and one YAML per validated play. Returns
    `(written_paths, errors)` where `errors` is a list of human-readable
    failure descriptions for plays that didn't validate.
    """
    EXTRACT_LOG_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = EXTRACT_LOG_DIR / f"page_{page_number:04d}.json"
    raw_path.write_text(json.dumps(raw_response, indent=2, default=str), encoding="utf-8")

    written: list[pathlib.Path] = []
    errors:  list[str] = []
    err_log: list[str] = []

    for idx, play in enumerate(page.plays):
        try:
            play_yaml = to_play_yaml_dict(play, source_page=page_number)
        except Exception as exc:
            msg = f"  play[{idx}] '{play.name}': failed to build YAML dict: {exc}"
            errors.append(msg); err_log.append(msg)
            continue

        play_errors = validate_play(play_yaml, raw_path)
        if play_errors:
            msg = (
                f"  play[{idx}] '{play_yaml.get('name')}': "
                + f"{len(play_errors)} validation error(s)\n    - "
                + "\n    - ".join(play_errors)
            )
            errors.append(msg); err_log.append(msg)
            continue

        out = output_path(play_yaml["team"], play_yaml)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            yaml.safe_dump(play_yaml, f, sort_keys=False, allow_unicode=True)
        written.append(out)

    if err_log:
        (raw_path.with_suffix(".errors.txt")).write_text(
            "\n".join(err_log), encoding="utf-8",
        )

    return written, errors


# ---------------------------------------------------------------------------
# Page range parsing
# ---------------------------------------------------------------------------

def parse_pages(spec: str | None, total: int) -> list[int]:
    """Parse a "1-50" / "1,3,5-9" / "all" spec into a sorted list of 1-based page numbers."""
    if not spec or spec == "all":
        return list(range(1, total + 1))
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return sorted(p for p in out if 1 <= p <= total)


# ---------------------------------------------------------------------------
# Cost tracking
# ---------------------------------------------------------------------------

def estimate_cost(usage: dict) -> float:
    return (
        usage["input_tokens"]               * (PRICE_INPUT_PER_MTOK       / 1_000_000)
        + usage["cache_creation_input_tokens"] * (PRICE_CACHE_WRITE_PER_MTOK / 1_000_000)
        + usage["cache_read_input_tokens"]     * (PRICE_CACHE_READ_PER_MTOK  / 1_000_000)
        + usage["output_tokens"]             * (PRICE_OUTPUT_PER_MTOK      / 1_000_000)
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Extract NBA plays from a playbook PDF")
    parser.add_argument("--pdf",     required=True, help="Path to the playbook PDF")
    parser.add_argument("--pages",   default="all",
                        help="Page range, e.g. '1-50' or '1,3,5-9' or 'all' (default)")
    parser.add_argument("--model",   default="claude-opus-4-7")
    parser.add_argument("--dpi",     type=int, default=150,
                        help="Render DPI for page images (default 150)")
    parser.add_argument("--resume",  action="store_true",
                        help="Skip pages whose raw response is already in plays/.extraction/")
    parser.add_argument("--max-cost", type=float, default=None,
                        help="Stop early if cumulative spend exceeds this dollar amount")
    parser.add_argument("--dry-run", action="store_true",
                        help="Render pages but skip the API call")
    args = parser.parse_args()

    pdf_path = pathlib.Path(args.pdf)
    if not pdf_path.exists():
        logger.error("PDF not found: %s", pdf_path)
        sys.exit(1)

    if not os.environ.get("ANTHROPIC_API_KEY") and not args.dry_run:
        logger.error("ANTHROPIC_API_KEY is not set")
        sys.exit(1)

    total = page_count(pdf_path)
    pages = parse_pages(args.pages, total)
    logger.info("PDF has %d pages; will process %d page(s)", total, len(pages))

    client = None
    if not args.dry_run:
        import anthropic
        client = anthropic.Anthropic()

    cumulative = {"input_tokens": 0, "cache_creation_input_tokens": 0,
                  "cache_read_input_tokens": 0, "output_tokens": 0}
    cumulative_cost = 0.0
    pages_with_plays  = 0   # pages that yielded ≥1 play
    pages_no_plays    = 0   # pages the model said had no play
    plays_written     = 0   # total YAML files written
    failed            = 0   # pages that errored or had validation failures
    skipped           = 0   # pages skipped via --resume

    for i, page_number in enumerate(pages, 1):
        if args.resume and already_extracted(page_number):
            skipped += 1
            continue

        try:
            png_bytes = render_pdf_page(pdf_path, page_number - 1, dpi=args.dpi)
        except Exception as exc:
            logger.error("Failed to render page %d: %s", page_number, exc)
            failed += 1
            continue

        if args.dry_run:
            logger.info("[dry-run] page %d rendered (%d bytes)", page_number, len(png_bytes))
            continue

        b64 = base64.standard_b64encode(png_bytes).decode("ascii")

        try:
            page, usage = extract_one_page(
                client, b64, page_number, model=args.model,
            )
        except Exception as exc:
            logger.error("API error on page %d: %s", page_number, exc)
            failed += 1
            time.sleep(1.5)   # gentle backoff after errors
            continue

        for k in cumulative:
            cumulative[k] += usage[k]
        cumulative_cost += estimate_cost(usage)

        raw_for_log = {"page_number": page_number, "usage": usage,
                       "extracted": page.model_dump()}
        written_paths, errors = write_outputs(page, page_number, raw_for_log)

        if not page.plays:
            pages_no_plays += 1
            logger.info("page %d: no plays (skipped)", page_number)
        else:
            pages_with_plays += 1
            plays_written += len(written_paths)
            if errors:
                failed += len(errors)
            for path in written_paths:
                logger.info("page %d → %s", page_number, path.relative_to(PLAYS_DIR.parent))

        if (i % 10) == 0 or i == len(pages):
            logger.info(
                "progress %d/%d  pages_with_plays=%d plays_written=%d skipped=%d failed=%d  spend≈$%.2f",
                i, len(pages), pages_with_plays, plays_written, skipped, failed, cumulative_cost,
            )

        if args.max_cost is not None and cumulative_cost >= args.max_cost:
            logger.warning("max-cost cap $%.2f reached — stopping early", args.max_cost)
            break

    logger.info(
        "DONE.  pages_processed=%d  pages_with_plays=%d  plays_written=%d  pages_no_plays=%d  "
        "skipped=%d  failed_plays=%d  total_spend≈$%.2f",
        len(pages), pages_with_plays, plays_written, pages_no_plays,
        skipped, failed, cumulative_cost,
    )
    logger.info(
        "tokens: input=%d cache_write=%d cache_read=%d output=%d",
        cumulative["input_tokens"], cumulative["cache_creation_input_tokens"],
        cumulative["cache_read_input_tokens"], cumulative["output_tokens"],
    )
    logger.info("Next: run `python -m ingestion.load_plays` to validate + load to DB.")


if __name__ == "__main__":
    main()
