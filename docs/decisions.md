# Decisions

Newest first. Each entry says what we chose, why, and what would change our mind.

## 2026-12-23: The app compares two fives and rates every play

The owner asked for it: pick a team and players on each side, then see how likely a play is to score and which plays suit the matchup. It replaces the suggestions by play type, which ignored the defense and showed 0.000 when there was no data. That code (`ml/play_recommender.py`, `POST /plays/recommend`) was deleted because nothing used it any more.

"Success" is scoring at least one point, because that is what the public data measures. The page can also rank by expected points, which favours threes.

## 2026-12-23: Defenders count for little, because the data says so

The old estimate could move a play by 30% on one defender's shooting percentage allowed. Tested on the next season, defenders' numbers taken at face value overstate their effect about twofold. The constants now in `ml/play_probability.py` make a predicted effect about the size of the real one.

*Would change if:* better defensive data appears, such as tracking of who contested each shot.

## 2026-12-23: Playmakers are found by passes, not position or finishes

The first version gave each role to whoever had finished the most possessions at it. That put Stephen Curry on the ball and never Draymond Green. The owner pointed out that Green often runs the offence while Curry moves without the ball. Tracking data agrees: Green sets up 13.6 shots per 36 minutes to Curry's 9.6. So passes that lead to a shot decide who can start a play and how much of it he finishes. The page also lets you choose who starts with the ball.

## 2026-12-23: "No data" instead of a default number

Missing stats used to become 1.000 or 0.000 points per possession, which looked like results. The API now returns `null` and the page says "No data" and why.

## 2026-12-22: The play library is generated, never edited

`build_library.py` writes every file in `plays/` from three sources: the PDF, Claude's meaning, and a short list of corrections. Hand edits are lost at the next build, on purpose. A fix has to be a rule or a listed exception with a reason, so we always know why a file says what it says, and improving the parser improves all 1,039 plays at once.

Claude Code agents wrote the meaning instead of the API. The owner asked for this, and it cost no API money. Ten Sonnet agents each read about 100 plays, because a pilot against Opus showed the same doubts raised and close agreement on roles. The price is that a rerun is a manual step and not a script.

*Would change if:* we add books often. Then the meaning step should become a script that calls the API.

## 2026-12-22: Named plays are drawn as a half court, with the basket at the top

This is how the books draw them, so a play on screen can be held against its page. Curves, wavy dribbles, screen bars and handoff marks also follow the book. The lineup suggestions still use the older full-court board.

## 2026-12-22: Read geometry from the PDF, use Claude for meaning

The playbooks are vector files, so positions and arrows can be read exactly, for free, in about a second. Claude is still needed for things that are not drawn (main shooter, action type, description) and for playbooks that are only pictures. Asking a model for numbers we can read directly costs money and adds mistakes. Measurements are in [play-geometry.md](play-geometry.md).

*Would change if:* a playbook we care about is a scan. Then Opus 5.6 reads it, and we check a sample by eye.

## 2026-12-22: Do not repair the old play files by hand (done: they were replaced the same day)

Only 8% of them have every action right, and their descriptions were written from the same misreadings. Fixing them one at a time would take longer than rebuilding and would hide which files can be trusted. One exception: a player at position (1111, 1111) was corrected because it was plainly corrupt, and loading now rejects positions off the court.

## 2026-12-22: Default model is Claude Opus 5.6 at medium effort

It costs less than Opus 4.7 ($4 in and $20 out per million tokens, against $5 and $25) and read the test pages far better. Medium is its default effort. Its thinking is billed as output and cannot be turned off, so measure the real cost per page on a small run first. Anthropic keeps Opus 5.6 requests for 30 days, which is fine for this project.

## 2026-12-22: uv and a lock file replace requirements.txt

`requirements.txt` set only minimum versions, so an install today got different packages from one in June. `uv.lock` pins exact versions, so the Mac, Windows and CI all run the same thing.

## 2026-12-22: The two playbook PDFs stay in the repo

The owner downloaded both for free from the internet and chose to keep them public. The geometry parser and its tests read them, so a fresh clone works without hunting for files. `.gitignore` still ignores any other PDF put in `data/playbook/`, so adding a new one is a deliberate step.

*Would change if:* someone with rights to them objects.

## 2026-12-22: What we took from the Claude Code playbook

Source: [Rethinking Claude Code best practices](https://claude.dev/blog/rethinking-claude-code-best-practices/) (16 December 2026).

| Idea | Here |
|---|---|
| CLAUDE.md holds only what the code can't show, with reasons | Yes. Folder tours live in READMEs for people |
| One script that runs every check, also used by CI | Yes, `scripts/check.sh` |
| A `verify` skill that runs the real app | Yes. The page had crashed on load for months while all 222 tests passed |
| Block commands that can't be undone | Yes, in `.claude/settings.json` |
| Tests that define "done" before the work starts | For the library rebuild. The audit was that test. Once the parser also wrote the files, the audit stopped being independent, so a blind reading decided it instead |
| A hook that stops Claude finishing while checks fail | Not yet. The post runs it only in cloud sessions, which we don't use |
| CODEOWNERS, approval policies, parallel cloud threads | No. They solve problems teams have |

## Earlier choices, kept

- **SQLite, not a database server.** One user, one machine.
- **One YAML file per play.** Easy to read and compare in git.
- **Synergy's play-type names** (Spotup, PRBallHandler and so on) label every action, so plays connect to the stats.
