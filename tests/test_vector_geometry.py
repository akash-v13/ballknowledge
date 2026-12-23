"""Exact PDF geometry, checked against pages read by eye.

The expected actions below were confirmed by looking at the printed pages, so
they are an independent check on the parser. Skipped when the playbook PDFs are
not on this machine (they are copyrighted and may not ship with the repo).
"""

import pytest

from ingestion.audit_plays import BOOKS, compare_play, drawn_actions
from ingestion.vector_geometry import Diagram, Mark, _assign_roles, distance_to_path, parse_page

NBA, LAKERS = BOOKS["2018-19"], BOOKS["2022-23"]
needs_nba = pytest.mark.skipif(not NBA.exists(), reason="2018-19 playbook PDF not present")
needs_lakers = pytest.mark.skipif(not LAKERS.exists(), reason="Lakers playbook PDF not present")


def read(book, page):
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(book))
    try:
        return parse_page(doc[page - 1])
    finally:
        doc.close()


def actions(diagram):
    return set(drawn_actions(diagram))


# --- real pages ------------------------------------------------------------

@needs_nba
def test_point_miami_reads_as_drawn():
    first, second = read(NBA, 12)
    assert (first.title, first.subtitle, first.ball_role) == ("Point Miami", "Half Court Sets", 1)
    assert actions(first) == {("pass_to_role", 1, 4), ("cut", 1, None), ("handoff_to", 4, 1)}
    assert actions(second) == {
        ("cut", 4, None), ("screen_for", 5, 1), ("dribble_to", 1, None), ("cut", 5, None),
    }
    # 1 starts far left near half court; the corners hug the sidelines.
    assert first.players[1] == pytest.approx((53.7, 3.9), abs=0.2)
    assert first.players[2] == pytest.approx((88.3, 1.2), abs=0.2)
    assert first.players[3] == pytest.approx((88.9, 49.0), abs=0.2)


@needs_nba
@pytest.mark.parametrize("page, frame, expected", [
    (409, 1, ("handoff_to", 5, 4)),    # the circled player gives the ball
    (671, 1, ("handoff_to", 5, 1)),
    (188, 0, ("handoff_to", 5, 1)),    # caught a pass, then hands off
    (831, 0, ("handoff_to", 4, 2)),    # dribbles into the handoff
    (336, 1, ("screen_for", 5, 1)),    # screen on a curving dribble
    (852, 1, ("screen_for", 5, 3)),    # the dribbler, not the nearer player popping out
    (884, 1, ("screen_for", 5, 2)),    # second screen of a stagger, not the first screener
])
def test_who_gives_and_who_is_screened(page, frame, expected):
    assert expected in actions(read(NBA, page)[frame])


@needs_nba
def test_a_pass_drawn_beside_a_defender_is_still_the_attackers():
    """Page 47: 1 stops next to x4 and kicks out. The pass used to vanish with x4's arrows."""
    (d,) = [d for d in read(NBA, 47) if d.title == "Indy - Quick"]
    assert [(m.actor, m.target) for m in d.marks if m.kind == "pass"] == [(1, 4)]


@needs_nba
def test_a_defenders_second_arrow_goes_to_the_attacker_beside_them():
    """Page 391: x1 and 4 stand together, and each of them has one arrow."""
    d = [d for d in read(NBA, 391) if d.title == "Double Drag - Punch vs Switch"][-1]
    assert [m.actor for m in d.marks if m.kind == "cut"] == [4]
    assert [(m.actor, m.target) for m in d.marks if m.kind == "pass"] == [(1, 4)]


@needs_nba
def test_defender_arrows_are_not_credited_to_the_offense():
    first = read(NBA, 433)[0]            # x1 and x5 both have arrows here
    assert len(first.defenders) == 2
    assert actions(first) == {("screen_for", 5, 1), ("dribble_to", 1, None), ("cut", 5, None)}


@needs_nba
@pytest.mark.parametrize("page", [121, 9])    # cropped backcourt; full court
def test_other_court_sizes_are_found(page):
    (diagram,) = read(NBA, page)
    assert set(diagram.players) == {1, 2, 3, 4, 5}


@needs_lakers
def test_captions_stay_with_their_own_diagram():
    diagrams = read(LAKERS, 10)
    assert [d.title for d in diagrams][:2] == ["Dribble at Slot: Pin Down", "Corner Entries"]
    assert diagrams[5].caption.startswith("3 sets a ghost screen for the ball handler")


@needs_nba
@needs_lakers
def test_screen_targets_agree_with_the_captions():
    """Some captions name both players. That is an answer we did not write."""
    import re

    import pypdfium2 as pdfium

    named = re.compile(r"\b([1-5]) (?:then )?sets? (?:an? )?(?:[\w'/&-]+ ){0,4}?(?:ball)?screens? for ([1-5])\b", re.I)
    agree = total = 0
    for book in (NBA, LAKERS):
        doc = pdfium.PdfDocument(str(book))
        for page in doc:
            for d in parse_page(page):
                for m in named.finditer(d.caption):
                    screener, freed = int(m[1]), int(m[2])
                    targets = [x.target for x in d.marks if x.kind == "screen" and x.actor == screener]
                    if targets:
                        total += 1
                        agree += freed in targets
        doc.close()
    assert total > 80
    assert agree / total >= 0.90


# --- logic, no PDF needed --------------------------------------------------

def test_a_roll_belongs_to_the_screener_not_the_nearest_number():
    d = Diagram("", "", "", players={1: (60, 25), 4: (70, 33), 5: (70, 20)}, ball_role=1, marks=[
        Mark("screen", [(70, 21.5), (66, 30)]),
        Mark("cut", [(66.2, 30.3), (88, 25)]),      # starts at the bar, near 4
    ])
    _assign_roles(d)
    assert [m.actor for m in d.marks] == [5, 5]


def test_distance_to_path_uses_the_segment_not_its_ends():
    assert distance_to_path((5, 3), [(0, 0), (10, 0)]) == 3


def test_compare_play_counts_wrong_targets_as_misses():
    d = Diagram("Fist", "", "", players={1: (60, 25), 5: (70, 25)}, marks=[
        Mark("screen", [(69, 25), (62, 25)], actor=5, target=1),
    ])
    play = {"id": "x", "name": "Fist", "season": "2018-19", "source_page": 1, "frames": [{
        "players": [{"role": 1, "x": 60, "y": 28}, {"role": 5, "x": 70, "y": 25}],
        "actions": [{"actor_role": 1, "type": "screen_for", "target_role": 5}],
    }]}
    result = compare_play(play, [d])
    assert sorted(result["errors_ft"]) == [0, 3]
    assert (result["hits"], result["drawn"], result["recorded"]) == (0, 1, 1)
