# From playbook page to coordinates

A play in this project is a set of frames. Each frame says where five players stand, in feet, and what they do next: cut, dribble, pass, hand off or screen. This page explains where those numbers come from and how far to trust them.

## Two ways to read a diagram

**Read the PDF directly** (`ingestion/vector_geometry.py`). Our two playbooks were exported from a program called FastDraw as vector files. The "4" on the page is real text at a known position, and an arrow is a real line with a start and an end. We read those and convert them to feet, using the court frame as a 50 ft ruler. It is exact and free, and it takes about one second for all 1,002 pages.

It then works out who does what. A line belongs to the player it starts beside, or to the player whose previous line ended there. That is how it knows a screener is also the one who rolls.

**Ask Claude to look at the page** (`ingestion/extract_plays.py`). This is needed for things that aren't drawn, such as who the main shooter is or a one-line description. It is also the only option for a playbook that exists only as photos or scans.

## How the library is built

`ingestion/build_library.py` joins the two (built 2026-12-22, 1,039 plays from 29 teams; the Grizzlies' section of the book is empty):

1. **Code reads the page.** Titles, positions, arrows, who holds the ball, and who does what. It also uses the next diagram and the caption to settle arrows that one diagram leaves open. If 4 has the ball in frame 2, 4 caught the pass at the end of frame 1.
2. **Claude adds the meaning.** One or two sentences, a role for each player (such as `Handoff`: "Takes 5's handoff and drives"), and who the play is for. Claude sees the picture and the arrows as text, but cannot change a coordinate. The brief is `ingestion/play_meaning_guide.md`.
3. **Claude reports doubts.** When the picture and the text disagree about who an arrow belongs to, the reader says so instead of quietly working around it. We checked every report against the page. The confirmed ones are in `ingestion/play_corrections.yaml`, with a reason for each.

Nobody edits the files in `plays/` by hand. A fix goes in the parser if it is a rule, or in the corrections file if it is one drawing. Then rebuild, and every other play stays the same:

```bash
uv run python -m ingestion.build_library build      # keeps the meaning, refreshes the geometry
uv run python -m ingestion.load_plays --strict
```

Step 2 ran inside Claude Code, on the owner's subscription, so it cost no API money. To do it again for a new book, `build_library export --out DIR` writes the pages in batches of 20 plays, readers write one JSON file per batch, and `build --answers DIR` checks and joins them. It writes nothing if any play fails a check.

## How accurate is it?

**Independent test (2026-12-22).** A Claude Opus 5.6 agent read 16 random pages (35 diagrams) that played no part in tuning the rules. It saw only the pictures.

| | Agreed with the library |
|---|---|
| Player positions within 3 ft | 175 of 175 |
| Actions (who, what, to whom, where) | 150 of 153 |

All three differences were about who a screen is for, and the reader had marked each one as unsure. One was our mistake and is now fixed. The page leaves the other two open.

**Other checks**

- The ball ends each diagram with the player who holds it in the next one 96% of the time. Most of the rest are passes the book draws as an option.
- Players finish a median of 1.4 ft from where the next diagram starts them.
- Readers reported 86 doubts and 84 were right. Searching for the same patterns elsewhere found 15 more that they had missed, so **some wrong screen targets surely remain**. Expect about one action in fifty to be wrong, and nearly all of those to be screen targets.

**What is softer.** Roles are a judgement. Two readers given the same 40 plays chose the same role 94% of the time and the same first shooter 38 times out of 40. They mostly differ on close calls, such as `Cut` or `Spotup` for a screener who then stands still.

**A warning about `audit_plays`.** It compares the files with the same parser that wrote them, so a high score is no longer proof. It still catches damage: hand edits, or a parser change that forgot a rebuild. It shows about 91% of plays fully matching, because it does not know about the corrections or the evidence from neighbouring diagrams.

## What the old files were like

The first library was read by Opus 4.7 from page images. Its typical position error was 13.1 ft, 23% of plays were mirrored, and 52% of the drawn actions were found. Four causes, worth remembering if a model ever has to read a scanned book:

1. The prompt put the "top of the key" at x=78, inside the lane, so players were pulled about 5 ft toward the basket.
2. It let the model choose left or right, so about a quarter of plays came out mirrored.
3. Its main worked example described the wrong play. "BOB - 3 Weak" frees player 3 in the weak-side corner. The example said the pass goes to 2.
4. It told the model to swap screener and cutter when its reading disagreed with a theory about play names. That turned correct readings into wrong ones.

Most of the gain comes from the newer model. On 12 random pages (19 diagrams), Opus 4.7 with the original prompt found 33 of 76 actions with a typical error of 14.1 ft. Opus 5.6 found 73 of 76 with the same prompt, and 74 with the corrected one, with a typical error of 0.1 ft. It scored as well on eight invented diagrams, tilted and blurred, so it was reading and not remembering.

## Try it

```bash
uv run python -m ingestion.vector_geometry --pdf "data/playbook/2018-19-NBA-Playbook.pdf" --page 12
uv run python -m ingestion.audit_plays --worst 20
```
