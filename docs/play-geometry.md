# From playbook page to coordinates

A play in this project is a set of frames. Each frame says where five players stand, in feet, and what they do next: cut, dribble, pass, hand off or screen. This page explains where those numbers come from and how far to trust them.

## Two ways to read a diagram

**Read the PDF directly** (`ingestion/vector_geometry.py`). Our two playbooks were exported from a program called FastDraw as vector files. The "4" on the page is real text at a known position, and an arrow is a real line with a start and an end. We read those and convert them to feet, using the court frame as a 50 ft ruler. It is exact and free, and it takes about one second for all 1,002 pages.

It then works out who does what. A line belongs to the player it starts beside, or to the player whose previous line ended there. That is how it knows a screener is also the one who rolls.

**Ask Claude to look at the page** (`ingestion/extract_plays.py`). This is needed for things that aren't drawn, such as who the main shooter is or a one-line description. It is also the only option for a playbook that exists only as photos or scans.

## How accurate is each one?

Measured on 2026-12-22 with `python -m ingestion.audit_plays`, using the direct PDF reading as the answer key.

| | Typical position error | Mirrored left-right | Actions found |
|---|---|---|---|
| Play files in `plays/` now (Opus 4.7, original prompt) | 13.1 ft | 23% of plays | 52% |

Then a blind test on 12 random pages (19 diagrams, 76 actions). Fresh Opus 5.6 agents saw only the page images.

| Same 12 pages | Typical position error | Mirrored | Actions found |
|---|---|---|---|
| Opus 4.7, original prompt (the files in `plays/`) | 14.1 ft | 8 of 19 | 33 of 76 |
| Opus 5.6, original prompt | 0.1 ft | 0 of 19 | 73 of 76 |
| Opus 5.6, corrected prompt | 0.1 ft | 0 of 19 | 74 of 76 |

Because those results looked too good, we ran a control with eight invented diagrams at random positions, tilted, blurred and heavily compressed. Opus 5.6 placed players within 0.3 ft (typical) and got 24 of 24 actions right.

**What this means.** The model upgrade explains almost all of the gain, and the prompt fix adds little on top. Every remaining disagreement is about which teammate a screen is meant for, and there the answer key is sometimes the one that is wrong.

**Limits of the test.** It is small. It ran through Claude Code agents, not through `extract_plays.py` and the API, so check a few pages with the audit before a full run.

**How good is the answer key?** Positions, arrow types and who owns each arrow matched on every page we compared by eye. Screen targets are the weak spot, because the page never says who a screen is for. Where a caption does say it ("4 sets a flare screen for 2"), the parser agrees 101 times out of 110. Treat about one screen target in twelve as uncertain.

## Why the old files are wrong

1. The prompt put the "top of the key" at x=78, inside the lane, so players were pulled about 5 ft toward the basket.
2. It let the model choose left or right, so about a quarter of plays came out mirrored.
3. Its main worked example described the wrong play. "BOB - 3 Weak" frees player 3 in the weak-side corner. The example said the pass goes to 2.
4. It told the model to swap screener and cutter when its reading disagreed with a theory about play names. That turned correct readings into wrong ones.

## Try it

```bash
uv run python -m ingestion.vector_geometry --pdf "data/playbook/2018-19-NBA-Playbook.pdf" --page 12
uv run python -m ingestion.audit_plays --worst 20
```
