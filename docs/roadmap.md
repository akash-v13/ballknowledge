# Roadmap

Last updated 2026-12-22.

## Where things stand

Working: the app, the play browser, loading 2025-26 and 2026-27 stats from `nba_api`, exact geometry from the PDFs, the audit, and all checks.

The play library was rebuilt from the PDFs on 2026-12-22: 1,039 plays, exact positions, and about 98% of actions right in a blind test ([details](play-geometry.md)). Named plays are now drawn the way the books draw them.

Not trustworthy: the points-per-possession estimate for a named play. Its inputs are now right, but nobody has compared its answers with real results.

Not tested against the live API: `extract_plays.py` after its move to Opus 5.6. Its tests use a stand-in for Claude.

## Next, in order

1. **Say "no data" clearly.** With an empty database the app shows 0.000 or 1.000 points per possession as if it were a result. Small, and it misleads anyone who clones the repo.
2. **Use geometry in the estimate.** Spacing, shot location and distance between players, checked against real results before we trust it. Now possible, because positions are exact.
3. **Find similar plays.** Search by shape: "plays like this one", across teams.
4. **Finish the play view.** Smooth movement along the drawn curves, and the same half-court drawing for lineup suggestions.

## Known problems

- Some screens still name the wrong player. When you find one, add it to `ingestion/play_corrections.yaml` and rebuild.
- The books draw options as if they happened in order. A frame can hold two passes where the coach means "either".
- The book gives some fake handoffs the same mark as real ones, so the arrows show a handoff there. The description tells what really happens.
- The suggestion whiteboard uses one starting layout for every play type, so a post-up starts like a pick and roll.
- `extract_plays --resume` keeps its page logs by page number only. Clear them before switching books, or pages from one are taken for the other.

## Later

- Recognise play types from tracking data, which would remove the dependency on Synergy numbers.
- Read plays from game video. The database has tables ready, but nothing is built.
