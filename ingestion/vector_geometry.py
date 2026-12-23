"""
ingestion/vector_geometry.py — Read play geometry straight out of a FastDraw PDF.

Why this exists
---------------
Both playbooks we use were exported from FastDraw as *vector* PDFs. The player
numbers are real text and every arrow is a real path, so positions and arrows
can be read exactly instead of being estimated from a picture by a model. This
module does that with no API calls. Use it as:

  - the source of truth for coordinates, and
  - the answer key when measuring how well a vision model reads a diagram.

It does NOT decide basketball meaning (Synergy action, shooters, descriptions).
That still needs a model or a person.

How FastDraw draws things
-------------------------
  thick stroked rectangle      the half-court frame (50 ft wide x 47 ft deep)
  digit 1-5                    an offensive player; a circle round it = has the ball
  small "x" + digit            a defender (ignored)
  solid line + arrowhead       cut
  dashed line + arrowhead      pass
  filled wavy ribbon + arrow   dribble
  solid line + thin bar        screen (the bar is the "T")
  line crossed by two ticks    handoff

Court coordinates (same as the rest of the project)
---------------------------------------------------
Feet. x runs 47 (half court) to 94 (baseline, basket end); full-court diagrams go
below 47. y runs 0 to 50, left to right as the diagram is printed.

Run:
    python -m ingestion.vector_geometry --pdf "data/playbook/2018-19-NBA-Playbook.pdf" --page 12
"""

import argparse
import ctypes
import json
import math
import pathlib
import re
from dataclasses import asdict, dataclass, field
from typing import Optional

COURT_WIDTH_FT = 50.0
BASELINE_X_FT = 94.0

Point = tuple[float, float]

# Tolerances, in feet. A shaft starts a little way outside the player's number
# (about 3 ft when the number is circled), so "starts at a player" is loose and
# "continues from the previous arrow" is tight.
CHAIN_FT = 1.6
ACTOR_FT = 7.0


@dataclass
class Mark:
    """One drawn arrow, screen or handoff, already in court feet."""
    kind: str                         # cut / pass / dribble / screen / handoff
    points: list[Point]               # start ... end; curves are sampled
    actor: Optional[int] = None
    target: Optional[int] = None
    actor_gap_ft: Optional[float] = None    # how far the shaft starts from the actor
    target_gap_ft: Optional[float] = None

    @property
    def start(self) -> Point:
        return self.points[0]

    @property
    def end(self) -> Point:
        return self.points[-1]


@dataclass
class Diagram:
    """One half-court drawing."""
    title: str
    subtitle: str
    caption: str
    players: dict[int, Point] = field(default_factory=dict)
    defenders: list[Point] = field(default_factory=list)
    ball_role: Optional[int] = None
    marks: list[Mark] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Small geometry helpers
# ---------------------------------------------------------------------------

def dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _bezier(p0: Point, p1: Point, p2: Point, p3: Point, n: int = 12) -> list[Point]:
    out = []
    for i in range(1, n + 1):
        t = i / n
        u = 1 - t
        out.append(tuple(
            u**3 * p0[k] + 3 * u * u * t * p1[k] + 3 * u * t * t * p2[k] + t**3 * p3[k]
            for k in (0, 1)
        ))
    return out


def distance_to_path(p: Point, path: list[Point]) -> float:
    """Shortest distance from a point to a polyline."""
    if len(path) == 1:
        return dist(p, path[0])
    best = math.inf
    for a, b in zip(path, path[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length_sq = dx * dx + dy * dy
        t = 0.0 if length_sq == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length_sq))
        best = min(best, dist(p, (a[0] + t * dx, a[1] + t * dy)))
    return best


# ---------------------------------------------------------------------------
# Reading raw shapes from the PDF
# ---------------------------------------------------------------------------

@dataclass
class _Shape:
    points: list[Point]     # flattened, in page points
    n_segments: int
    filled: bool
    dashed: bool
    width: float
    is_curve: bool
    court_line: bool        # drawn as part of the empty court


def _read_shapes(page) -> list[_Shape]:
    import pypdfium2.raw as r

    shapes = []
    for obj in page.get_objects(filter=[r.FPDF_PAGEOBJ_PATH], max_depth=4):
        fill_mode, stroke = ctypes.c_int(), ctypes.c_int()
        r.FPDFPath_GetDrawMode(obj.raw, fill_mode, stroke)
        rgb = [ctypes.c_uint() for _ in range(4)]
        r.FPDFPageObj_GetFillColor(obj.raw, *rgb)
        width = ctypes.c_float()
        r.FPDFPageObj_GetStrokeWidth(obj.raw, width)
        matrix = obj.get_matrix()
        scale = math.sqrt(abs(matrix.a * matrix.d - matrix.b * matrix.c))
        n = r.FPDFPath_CountSegments(obj.raw)

        raw: list[tuple[int, Point]] = []
        for j in range(n):
            seg = r.FPDFPath_GetPathSegment(obj.raw, j)
            x, y = ctypes.c_float(), ctypes.c_float()
            r.FPDFPathSegment_GetPoint(seg, x, y)
            raw.append((r.FPDFPathSegment_GetType(seg), matrix.on_point(x.value, y.value)))

        points: list[Point] = []
        is_curve = False
        j = 0
        while j < len(raw):
            kind, p = raw[j]
            if kind == r.FPDF_SEGMENT_BEZIERTO and points and j + 2 < len(raw):
                points += _bezier(points[-1], p, raw[j + 1][1], raw[j + 2][1])
                is_curve = True
                j += 3
            else:
                points.append(p)
                j += 1

        shapes.append(_Shape(
            points=points, n_segments=n,
            filled=fill_mode.value != 0 and not stroke.value,
            dashed=r.FPDFPageObj_GetDashCount(obj.raw) > 0,
            width=width.value * scale, is_curve=is_curve,
            # FastDraw leaves the fill colour white while drawing the court and
            # switches it before drawing the play.
            court_line=all(c.value == 255 for c in rgb[:3]),
        ))
    return shapes


def _bbox(points: list[Point]) -> tuple[float, float, float, float]:
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _is_frame(s: _Shape) -> bool:
    if s.filled or s.n_segments != 5 or s.width < 1.3:
        return False
    x0, y0, x1, y1 = _bbox(s.points)
    # Usually a 47 ft half court. Some pages crop the backcourt off, and
    # early-offense or full-court plays show up to the whole 94 ft.
    return x1 - x0 > 100 and 0.4 < (y1 - y0) / (x1 - x0) < 1.95


def _is_ball_circle(s: _Shape) -> bool:
    if s.filled or s.court_line or s.n_segments != 13:
        return False
    x0, y0, x1, y1 = _bbox(s.points)
    return abs((x1 - x0) - (y1 - y0)) < 0.5 and x1 - x0 < 30


def _four_sides(s: _Shape) -> list[float]:
    return [dist(a, b) for a, b in zip(s.points, s.points[1:])]


def _is_screen_bar(s: _Shape) -> bool:
    """The "T": a filled rectangle about ten times longer than it is thick."""
    if not s.filled or s.n_segments != 5:
        return False
    a, b, c, d = _four_sides(s)
    return abs(a - c) < 0.4 and abs(b - d) < 0.4 and max(a, b) > 4 * min(a, b)


def _is_arrowhead(s: _Shape) -> bool:
    return s.filled and s.n_segments == 5 and not _is_screen_bar(s) and max(_four_sides(s)) < 20


# ---------------------------------------------------------------------------
# Shapes -> marks
# ---------------------------------------------------------------------------

def _group_marks(shapes: list[_Shape]) -> list[tuple[str, list[Point]]]:
    """Pair each shaft with the arrowhead or bar drawn straight after it."""
    marks: list[tuple[str, list[Point]]] = []
    shaft: list[Point] = []
    dashed = wavy = False
    i = 0
    while i < len(shapes):
        s = shapes[i]
        if _is_arrowhead(s) and shaft:
            kind = "dribble" if wavy else "pass" if dashed else "cut"
            marks.append((kind, shaft + [s.points[0]]))    # point 0 is the tip
            shaft, dashed, wavy = [], False, False
        elif _is_screen_bar(s) and shaft:
            x0, y0, x1, y1 = _bbox(s.points)
            marks.append(("screen", shaft + [((x0 + x1) / 2, (y0 + y1) / 2)]))
            shaft, dashed, wavy = [], False, False
        elif s.filled and s.n_segments > 40:
            shaft = (shaft or []) + _ribbon_route(s.points)
            wavy = True
        elif not s.filled and _is_handoff(shapes[i:i + 3]):
            marks.append(("handoff", [s.points[0], s.points[-1]]))
            shaft, dashed, wavy = [], False, False
            i += 3
            continue
        elif not s.filled:
            joins = shaft and dist(shaft[-1], s.points[0]) < 2.0
            shaft = shaft + s.points[1:] if joins else list(s.points)
            dashed = s.dashed
            wavy = wavy and bool(joins)
        i += 1
    return marks


def _ribbon_route(outline: list[Point], samples: int = 14) -> list[Point]:
    """Centre line of a wavy dribble ribbon.

    The ribbon is an outline that runs out along one side and back along the
    other. Averaging short runs of the outward half cancels the waves.
    """
    far = max(range(len(outline)), key=lambda i: dist(outline[i], outline[0]))
    out = outline[:far + 1]
    step = max(1, len(out) // samples)
    route = [out[0]]
    for i in range(0, len(out), step):
        run = out[i:i + step]
        route.append((sum(p[0] for p in run) / len(run), sum(p[1] for p in run) / len(run)))
    return route + [out[-1]]


def _is_handoff(trio: list[_Shape]) -> bool:
    if len(trio) < 3 or any(s.filled or s.n_segments != 2 for s in trio):
        return False
    bar, t1, t2 = trio
    if not 8 < dist(*bar.points) < 30:
        return False
    if abs(dist(*t1.points) - dist(*t2.points)) > 0.5 or dist(t1.points[0], t2.points[0]) > 12:
        return False
    ux, uy = bar.points[1][0] - bar.points[0][0], bar.points[1][1] - bar.points[0][1]
    vx, vy = t1.points[1][0] - t1.points[0][0], t1.points[1][1] - t1.points[0][1]
    return abs(ux * vx + uy * vy) < 0.15 * math.hypot(ux, uy) * math.hypot(vx, vy)


# ---------------------------------------------------------------------------
# Who does what
# ---------------------------------------------------------------------------

def _assign_roles(d: Diagram) -> None:
    """Fill in actor and target on every mark.

    Each mark starts at a player or where that player's previous arrow ended,
    so ownership is resolved closest-first and grows outward along the chains.
    """
    if not d.players:
        return
    trail: dict[int, list[Point]] = {role: [p] for role, p in d.players.items()}
    # Defenders get negative ids so their arrows are claimed here and dropped below.
    trail |= {-1 - i: [p] for i, p in enumerate(d.defenders)}
    # A defender only ever runs, so a pass drawn beside "x4" is not x4's. A defender's
    # second arrow is less likely to be theirs when an attacker stands just as close.
    todo = [m for m in d.marks if m.kind != "handoff"]
    moved: set[int] = set()

    while todo:
        best = None
        for m in todo:
            for role, spots in trail.items():
                if role < 0 and m.kind != "cut":
                    continue
                for k, spot in enumerate(spots):
                    gap = dist(m.start, spot)
                    # Prefer a tight chain onto an earlier arrow over a loose
                    # match to somebody else's number.
                    score = gap if k == 0 else gap + (0 if gap <= CHAIN_FT else 3.0)
                    if k == 0 and role in moved:
                        score += 1.0
                    if best is None or score < best[0]:
                        best = (score, gap, m, role)
        _, gap, m, role = best
        m.actor, m.actor_gap_ft = role, round(gap, 2)
        if role < 0:
            moved.add(role)
        if m.kind in ("cut", "dribble", "screen"):
            trail[role].append(m.end)
        todo.remove(m)
    d.marks = [m for m in d.marks if m.actor is None or m.actor > 0]

    def nearest(point: Point, exclude: Optional[int], spots_of) -> tuple[Optional[int], float]:
        options = [(min(dist(point, s) for s in spots_of(r)), r) for r in d.players if r != exclude]
        gap, role = min(options) if options else (math.inf, None)
        return role, gap

    for m in d.marks:
        if m.kind == "pass":
            m.target, gap = nearest(m.end, m.actor, trail.get)
            m.target_gap_ft = round(gap, 2)
        elif m.kind == "screen":
            m.target, gap = _screened_player(d, m)
            m.target_gap_ft = round(gap, 2)
        elif m.kind == "handoff":
            centre = ((m.start[0] + m.end[0]) / 2, (m.start[1] + m.end[1]) / 2)
            # The taker is often drawn running straight past the spot, so measure to
            # the whole path. Standing or stopping there is slightly stronger evidence.
            reach = {
                r: min([dist(centre, s) for s in trail[r]]
                       + [distance_to_path(centre, o.points) + 1.0 for o in d.marks if o.actor == r and o.kind in ("cut", "dribble")])
                for r in d.players
            }
            giver, taker = sorted(reach, key=reach.get)[:2]
            g1, g2 = reach[giver], reach[taker]
            if _had_ball_first(d, taker, centre) > _had_ball_first(d, giver, centre):
                giver, taker, g1, g2 = taker, giver, g2, g1
            m.actor, m.target = giver, taker
            m.actor_gap_ft, m.target_gap_ft = round(g1, 2), round(g2, 2)


def _screened_player(d: Diagram, screen: Mark) -> tuple[Optional[int], float]:
    """Who a screen is for: usually the player whose path runs past the bar.

    Distance alone picks the wrong player when bodies are close together, so it
    is nudged by what screens are for. They free somebody who is moving, most
    often the dribbler. A player standing still, setting a screen of their own, or
    popping out of one, is a less likely target.

    The nudges (in feet) were fitted against captions that name both players,
    such as "4 sets a flare screen for 2". They agree on 103 of 110, so treat
    roughly one screen target in fifteen as uncertain.
    """
    options = []
    for role, spot in d.players.items():
        if role == screen.actor:
            continue
        own_bars = [o.end for o in d.marks if o.actor == role and o.kind == "screen"]
        gap = dist(screen.end, spot)
        # Standing still, or part of the same stagger.
        cost = gap + (3.0 if own_bars else 1.0)
        for o in d.marks:
            if o.actor == role and o.kind in ("cut", "dribble", "screen"):
                near = distance_to_path(screen.end, o.points)
                popping = any(dist(o.start, bar) <= CHAIN_FT for bar in own_bars)
                adjusted = near + {"dribble": -1.0, "screen": 3.0}.get(o.kind, 0.0) + (2.0 if popping else 0)
                if adjusted < cost:
                    gap, cost = near, adjusted
        options.append((cost, gap, role))
    if not options:
        return None, math.inf
    _, gap, role = min(options)
    return role, gap


def _had_ball_first(d: Diagram, role: int, spot: Point) -> int:
    """Evidence that `role` brought the ball to a handoff drawn at `spot`."""
    score = 0
    if role == d.ball_role and not any(m.kind == "pass" and m.actor == role for m in d.marks):
        score += 2
    for m in d.marks:
        if m.kind == "pass" and m.target == role:
            score += 3                                   # caught it before giving it
        elif m.kind == "dribble" and m.actor == role:
            # Dribbling into the spot means giver; dribbling away means taker.
            score += 1 if dist(m.end, spot) < dist(m.start, spot) else -2
    return score


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_SUFFIX_RE = re.compile(r"\s*\(\s*\d+\s*/\s*\d+\s*\)\s*$")


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def parse_page(page) -> list[Diagram]:
    """Return every half-court diagram on a pypdfium2 page, in reading order."""
    import pypdfium2.raw as r

    shapes = _read_shapes(page)
    frames = [_bbox(s.points) for s in shapes if _is_frame(s)]
    frames.sort(key=lambda b: (-round(b[3] / 20), b[0]))
    if not frames:
        return []

    text = page.get_textpage()
    chars = []
    for i in range(text.count_chars()):
        ch = chr(r.FPDFText_GetUnicode(text.raw, i))
        if ch.strip():
            left, bottom, right, top = text.get_charbox(i)
            chars.append((ch, (left + right) / 2, (bottom + top) / 2, top - bottom))

    diagrams = []
    for x0, y0, x1, y1 in frames:
        ft = COURT_WIDTH_FT / (x1 - x0)

        def to_court(p: Point) -> Point:
            return round(BASELINE_X_FT - (y1 - p[1]) * ft, 2), round((p[0] - x0) * ft, 2)

        # Text is laid out inside a slightly wider "cell" around the frame: two
        # centred lines above (play title, then family or set name) and the
        # caption below, running down to the next row's titles.
        cx0, cx1, cell_top = _cell(shapes, (x0, y0, x1, y1))
        numbers = _player_numbers(chars, (x0, y0, x1, y1), frames)
        above = [c for c in chars if cx0 <= c[1] <= cx1 and cell_top - 4 < c[2] < cell_top + 30]
        rows = _row_heights([c for c in above if c not in numbers])
        lines = []
        for y in rows:
            line = text.get_text_bounded(cx0, y - 3, cx1, y + 3)
            # An inbounder is sometimes printed on top of the title.
            for ch, cx, cy, h in numbers:
                if cx0 <= cx <= cx1 and abs(cy - y) < 3 + h / 2:
                    line = re.sub(rf"(?<!\S){ch}(?!\S)", " ", line, count=1)
            lines.append(_clean(line))
        lower = [
            _cell(shapes, b)[2] for b in frames
            if b[3] < y0 and b[0] < x1 and b[2] > x0
        ]
        floor = max(lower) + 28 if lower else 40
        caption = ""
        if y0 - 3 > floor:
            caption = _clean(text.get_text_bounded(cx0, floor, cx1, y0 - 3))
            caption = re.sub(r"\bpg\. \d+\s*", "", caption).strip()

        d = Diagram(
            title=_SUFFIX_RE.sub("", lines[1]) if len(lines) > 1 else "",
            subtitle=lines[0] if lines else "",
            caption=caption,
        )

        for ch, cx, cy, _ in numbers:
            if any(o[0] in "xX" and 0 < cx - o[1] < 9 and abs(cy - o[2]) < 5 for o in chars):
                d.defenders.append(to_court((cx - 3, cy)))
            elif int(ch) not in d.players:
                d.players[int(ch)] = to_court((cx, cy))

        own = [
            s for s in shapes
            if not s.court_line and not _is_frame(s)
            and _belongs((sum(p[0] for p in s.points) / len(s.points),
                          sum(p[1] for p in s.points) / len(s.points)), (x0, y0, x1, y1), frames)
        ]
        for s in own:
            if _is_ball_circle(s) and d.players:
                bx0, by0, bx1, by1 = _bbox(s.points)
                centre = to_court(((bx0 + bx1) / 2, (by0 + by1) / 2))
                role = min(d.players, key=lambda q: dist(d.players[q], centre))
                if dist(d.players[role], centre) < 2.5:
                    d.ball_role = role
        for kind, pts in _group_marks([s for s in own if not _is_ball_circle(s)]):
            d.marks.append(Mark(kind=kind, points=[to_court(p) for p in pts]))
        _assign_roles(d)
        diagrams.append(d)
    return diagrams


Box = tuple[float, float, float, float]

# How far outside the frame a player can be drawn, in page points. Inbounders
# stand well out of bounds: up to 17 points at the side and 21 above the baseline.
SIDE_PAD, TOP_PAD, BOTTOM_PAD = 22, 26, 14


def _gap_to_box(p: Point, box: Box) -> float:
    x0, y0, x1, y1 = box
    return math.hypot(max(x0 - p[0], 0, p[0] - x1), max(y0 - p[1], 0, p[1] - y1))


def _belongs(p: Point, frame: Box, frames: list[Box]) -> bool:
    """True when `p` is in or just around `frame` and no other frame is nearer."""
    x0, y0, x1, y1 = frame
    if not (x0 - SIDE_PAD <= p[0] <= x1 + SIDE_PAD and y0 - BOTTOM_PAD <= p[1] <= y1 + TOP_PAD):
        return False
    return _gap_to_box(p, frame) <= min(_gap_to_box(p, f) for f in frames)


def _player_numbers(chars: list[tuple], frame: Box, frames: list[Box]) -> list[tuple]:
    """Digits 1-5 that are players or defenders, not part of a title or caption.

    Player numbers are printed large and stand alone. The "2" in a title such as
    "Zipper Fist (1/2)" is large enough too, but has other characters beside it.
    """
    digits = [c for c in chars if c[0] in "12345" and _belongs((c[1], c[2]), frame, frames)]
    in_court = [c[3] for c in digits if _gap_to_box((c[1], c[2]), frame) == 0]
    if not in_court:
        return []
    x0, y0, x1, y1 = frame
    out = []
    for c in digits:
        inside = _gap_to_box((c[1], c[2]), frame) == 0
        defender = any(o[0] in "xX" and 0 < c[1] - o[1] < 9 and abs(c[2] - o[2]) < 5 for o in chars)
        in_a_word = any(o is not c and abs(o[1] - c[1]) < 7 and abs(o[2] - c[2]) < 1.5 for o in chars)
        if (c[3] >= 0.75 * max(in_court) and (inside or not in_a_word)) or (defender and inside):
            out.append(c)
    return out


def _cell(shapes: list[_Shape], frame: tuple[float, float, float, float]) -> tuple[float, float, float]:
    """(left, right, top) of the white box FastDraw paints behind a diagram."""
    x0, y0, x1, y1 = frame
    for s in shapes:
        if s.filled and s.court_line and s.n_segments == 5:
            bx0, by0, bx1, by1 = _bbox(s.points)
            if bx0 <= x0 + 1 and bx1 >= x1 - 1 and by0 <= y0 + 1 and by1 >= y1 - 1:
                return bx0 - 2, bx1 + 2, by1
    return x0 - 6, x1 + 6, y1


def _row_heights(chars: list[tuple]) -> list[float]:
    """Vertical centre of each text line, nearest the frame first."""
    rows: list[list[float]] = []
    for y in sorted(c[2] for c in chars if c[3] > 3):    # skip dots and dashes
        if rows and y - rows[-1][-1] < 4:
            rows[-1].append(y)
        else:
            rows.append([y])
    return [sum(r) / len(r) for r in rows]


def main() -> None:
    import pypdfium2 as pdfium

    ap = argparse.ArgumentParser(description="Print the exact geometry of one playbook page as JSON")
    ap.add_argument("--pdf", required=True, type=pathlib.Path)
    ap.add_argument("--page", required=True, type=int, help="1-based page number")
    args = ap.parse_args()
    doc = pdfium.PdfDocument(str(args.pdf))
    try:
        print(json.dumps([asdict(d) for d in parse_page(doc[args.page - 1])], indent=1))
    finally:
        doc.close()


if __name__ == "__main__":
    main()
