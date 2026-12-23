# Roadmap

Last updated 2026-12-23.

## Where things stand

Working: pick two fives and see every play ranked by its chance to score, with the reasons and the drawing. Missing stats show as "No data". Also working: loading stats from `nba_api`, exact geometry from the PDFs, the audit, and all checks.

The play library was rebuilt from the PDFs on 2026-12-22: 1,039 plays, exact positions, and about 98% of actions right in a blind test ([details](play-geometry.md)).

Tested: what players and defenders do, predicted on seasons the estimate had not seen ([results](data-and-models.md#how-far-to-trust-it)). Not tested: the number for a whole play, because no public data says which play a team ran.

Not tested against the live API: `extract_plays.py` after its move to Opus 5.6. Its tests use a stand-in for Claude.

## Next, in order

1. **Use geometry in the estimate.** Many plays share a number because the estimate sees only who does which job. Spacing, shot location and the number of screens could separate them. Check each against real results before trusting it.
2. **Find similar plays.** Search by shape: "plays like this one", across teams.
3. **Finish the play view.** Smooth movement along the drawn curves.

## Known problems

- Some screens still name the wrong player. When you find one, add it to `ingestion/play_corrections.yaml` and rebuild.
- The books draw options as if they happened in order. A frame can hold two passes where the coach means "either".
- The book gives some fake handoffs the same mark as real ones, so the arrows show a handoff there. The description tells what really happens.
- A few captions repeat typing mistakes from the books.
- The default five is the most used one, which can miss a star who has been injured. Change it on the page.
- `extract_plays --resume` keeps its page logs by page number only. Clear them before switching books, or pages from one are taken for the other.

## Later

- Recognise play types from tracking data, which would remove the dependency on Synergy numbers.
- Read plays from game video. The database has tables ready, but nothing is built.
