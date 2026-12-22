# Roadmap

Last updated 2026-12-22.

## Where things stand

Working: the app, the play browser, loading 2025-26 and 2026-27 stats from `nba_api`, exact geometry from the PDFs, the audit, and all checks.

Not trustworthy: the content of `plays/`, and any play estimate built on it.

Not tested against the live API: `extract_plays.py` after its move to Opus 5.6. Its tests use a stand-in for Claude.

## Next, in order

1. **Rebuild the play library.** Take titles, positions, arrows, handoffs and screens from the PDF. Ask Claude only for action types, shooters and a description, and give it the exact geometry. *Done when* the audit shows positions within 1 ft, at least 95% of actions match, and every play in the PDFs has a file. The PDFs contain about 1,043 plays and the library has 1,006. Some are missing because two plays with the same team and name overwrite each other.
2. **A better play view.** Half court instead of full court with half of it empty, curved paths, wavy dribbles, screen bars, handoff marks, and smooth movement between frames. The geometry for all of this now exists.
3. **Say "no data" clearly.** With an empty database the app shows 0.000 or 1.000 points per possession as if it were a result.
4. **Use geometry in the estimate.** Spacing, shot location and distance between players, checked against real results before we trust it.
5. **Find similar plays.** Search by shape: "plays like this one", across teams.

## Known problems

- The suggestion whiteboard uses one starting layout for every play type, so a post-up starts like a pick and roll.
- `extract_plays --resume` keeps its page logs by page number only. Clear them before switching books, or pages from one are taken for the other.

## Later

- Recognise play types from tracking data, which would remove the dependency on Synergy numbers.
- Read plays from game video. The database has tables ready, but nothing is built.
