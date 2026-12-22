"""tests/test_build_library.py — joining the PDF's geometry with Claude's meaning."""

import json

import pytest
import yaml

from ingestion import build_library as lib
from ingestion.audit_plays import BOOKS
from ingestion.load_plays import validate_play
from ingestion.vector_geometry import Diagram, Mark

needs_books = pytest.mark.skipif(not all(p.exists() for p in BOOKS.values()), reason="playbook PDFs not present")


@pytest.fixture(scope="module")
def plays():
    return {p.id: p for season in BOOKS for p in lib.read_plays(season)}


def mark(kind, actor, start, end, target=None):
    return Mark(kind=kind, points=[start, end], actor=actor, target=target, actor_gap_ft=1.0, target_gap_ft=1.0)


def diagram(ball, players, *marks):
    return Diagram(title="Test", subtitle="Half Court Sets", caption="", players=players, ball_role=ball, marks=list(marks))


SPOTS = {1: (62.0, 25.0), 2: (90.0, 2.0), 3: (90.0, 48.0), 4: (75.0, 15.0), 5: (75.0, 35.0)}


# --- the real books

@needs_books
def test_every_play_in_the_books_is_found(plays):
    assert len(plays) == 1039
    assert len({p.team for p in plays.values()}) == 29      # the Grizzlies' section is empty
    assert all(set(d.players) == {1, 2, 3, 4, 5} for p in plays.values() for d in p.diagrams)


@needs_books
def test_plays_with_the_same_name_do_not_overwrite_each_other(plays):
    """These two Warriors plays share a name, and one used to replace the other."""
    assert plays["gsw_quick_backdoor_2018_19"].source_page == 275
    assert plays["gsw_quick_backdoor_p276_2018_19"].source_page == 276


@needs_books
def test_a_play_split_over_two_pages_is_one_play(plays):
    assert plays["lal_zipper_lob_elbow_exit_2022_23"].pages == [64, 64, 64, 65]


@needs_books
def test_team_comes_from_the_header_not_the_play_name(plays):
    assert "den_circle_knicks_2018_19" in plays
    assert not any(p.team == "NYK" and "Knicks" in p.name for p in plays.values())


@needs_books
def test_one_diagram_leads_into_the_next(plays):
    """Nobody told the parser where players end up, so this checks who owns each arrow."""
    ball = together = close = total = 0
    for p in plays.values():
        for now, after in zip(p.diagrams, p.diagrams[1:]):
            if now.ball_role and after.ball_role:
                together += 1
                ball += lib.ball_after(now) == after.ball_role
            for role, spot in lib.ends(now).items():
                total += 1
                close += lib.dist(spot, after.players[role]) < 10
    assert ball / together > 0.95
    assert close / total > 0.95


# --- family

@pytest.mark.parametrize("name, section, family", [
    ("SOB - Chicago", "Half Court Sets", "SLOB"),
    ("3 Exit", "Baseline out of Bounds", "BOB"),
    ("EOG - Keep", "After Time Out", "EOG"),
    ("Horns - Lift", "Horns", "HC"),
])
def test_family(name, section, family):
    assert lib._family(name, section) == family


# --- order of events

def test_a_player_passes_before_leaving():
    d = diagram(1, SPOTS, mark("cut", 1, (62, 25), (90, 10)), mark("pass", 1, (62, 25), (75, 35), target=5))
    assert [m.kind for m in lib.order_marks(d)] == ["pass", "cut"]


def test_a_pass_waits_for_the_cutter_and_the_cutter_for_the_screen():
    d = diagram(
        1, SPOTS,
        mark("pass", 1, (62, 25), (65, 45), target=3),
        mark("cut", 3, (90, 48), (65, 45)),
        mark("screen", 5, (75, 35), (80, 46), target=3),
    )
    assert [m.kind for m in lib.order_marks(d)] == ["screen", "cut", "pass"]
    assert lib.ball_after(d) == 3


def test_a_handoff_comes_before_the_taker_dribbles_away():
    d = diagram(
        5, SPOTS,
        mark("dribble", 1, (74, 34), (88, 28)),
        mark("handoff", 5, (74, 34), (74, 35), target=1),
        mark("cut", 1, (62, 25), (74, 34)),
    )
    assert [m.kind for m in lib.order_marks(d)] == ["cut", "handoff", "dribble"]


def test_the_next_diagram_settles_who_owns_an_arrow():
    """2 and 3 stand together. The page after shows it was 2 who left."""
    start = {**SPOTS, 2: (75.0, 40.0), 3: (75.0, 42.0)}
    now = diagram(1, start, mark("cut", 3, (75, 41), (90, 3)))
    after = diagram(1, {**start, 2: (90.0, 3.0)})
    lib._settle_shared_spots(now, after)
    assert now.marks[0].actor == 2


# --- meaning and output

GOOD = {
    "description": "1 dribbles off a screen from 5 and scores.",
    "roles": [["PRBallHandler", "Attacks off 5"], ["Spotup", "Spaces"], ["Spotup", "Spaces"],
              ["Spotup", "Spaces"], ["PRRollMan", "Screens and rolls"]],
    "shooters": [1, 5],
}


@pytest.mark.parametrize("change, problem", [
    ({"roles": GOOD["roles"][:4]}, "all five"),
    ({"roles": [["Dunk", "x"]] + GOOD["roles"][1:]}, "role 1"),
    ({"shooters": []}, "shooters"),
    ({"shooters": [1, 1]}, "shooters"),
    ({"description": ""}, "description"),
])
def test_bad_meanings_are_caught(change, problem):
    assert lib.check_meaning(GOOD) == []
    assert any(problem in p for p in lib.check_meaning({**GOOD, **change}))


def _play():
    d = diagram(1, SPOTS, mark("screen", 5, (75, 35), (64, 29), target=1))
    d.marks.append(Mark("dribble", [(62, 25), (66, 34), (80, 34)], actor=1))
    return lib.Play("tst_play", "Play", "HC", "ATL", "2018-19", 12, [d], [12])


def test_written_yaml_loads_and_keeps_the_shape_of_a_curve():
    play = yaml.safe_load(lib.to_yaml(lib.assemble(_play(), GOOD)))
    assert validate_play(play, "tst") == []
    screen, dribble = play["frames"][0]["actions"]
    assert (screen["target_role"], screen["to_x"]) == (1, 64.0)
    assert dribble["via"] == [[66.0, 34.0]]
    assert play["frames"][0]["ball"] == 1


def test_build_writes_nothing_when_a_play_has_no_meaning(tmp_path, monkeypatch):
    monkeypatch.setattr(lib, "BOOKS", {"2018-19": None})
    monkeypatch.setattr(lib, "read_plays", lambda season: [_play()])
    library, answers = tmp_path / "plays", tmp_path / "answers"
    answers.mkdir()
    (library / "atl").mkdir(parents=True)
    old = library / "atl" / "old_play.yaml"
    old.write_text("id: old_play\n")

    with pytest.raises(SystemExit, match="Nothing written"):
        lib.build(answers, library)
    assert old.exists()

    (answers / "batch_01.json").write_text(json.dumps({"tst_play": GOOD}))
    lib.build(answers, library)
    assert [p.name for p in library.rglob("*.yaml")] == ["tst_play.yaml"]

    # With no answers, the meaning already in the library is kept.
    before = (library / "atl" / "tst_play.yaml").read_text()
    lib.build(None, library)
    assert (library / "atl" / "tst_play.yaml").read_text() == before


# --- the corrections file

@needs_books
def test_corrections_reach_the_play(plays):
    """Every Nash play has 1 and 5 screening for the player who catches, not for each other."""
    screens = [(m.actor, m.target) for m in plays["okc_horns_nash_2018_19"].diagrams[0].marks if m.kind == "screen"]
    assert sorted(screens) == [(1, 2), (5, 2)]


def play_with(*marks):
    p = lib.Play("test_2018_19", "Test", "HC", "BOS", "2018-19", 1)
    p.diagrams.append(diagram(1, SPOTS, *marks))
    return p


def test_an_out_of_date_correction_stops_the_build():
    p = play_with(mark("cut", 4, SPOTS[4], (88.0, 25.0)))
    with pytest.raises(SystemExit, match="no longer has"):
        lib._apply_corrections(p, {1: [{"was": "2 cuts to the rim", "actor": 3}]})


def test_a_correction_that_fits_two_arrows_must_say_which():
    p = play_with(mark("screen", 5, SPOTS[5], (64.0, 25.0), 2), mark("screen", 5, SPOTS[5], (64.5, 25.5), 2))
    same = lib.say(p.diagrams[0].marks[0])
    with pytest.raises(SystemExit, match="which"):
        lib._apply_corrections(p, {1: [{"was": same, "target": 1}]})
    lib._apply_corrections(p, {1: [{"was": same, "which": 2, "target": 1}]})
    assert sorted(m.target for m in p.diagrams[0].marks) == [1, 2]
