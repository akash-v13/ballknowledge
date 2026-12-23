# BallKnowledge

NBA play library read from playbook PDFs, a SQLite stats warehouse, and a FastAPI page that ranks every play for five attackers against five defenders.

- `scripts/check.sh` runs lint and every test in about 15 seconds. Run it before calling work done. CI runs the same file.
- `uv run start.py` runs the app. For anything visible, use the `verify` skill, because no unit test runs the page's JavaScript.

## What the code does not tell you

- **Court coordinates** are feet on a 94 x 50 court. The attacking baseline is x=94, the free-throw line x=75, the top of the arc x=65, and half court x=47. y=0 is the left sideline as the diagram is printed. An earlier prompt called x=78 "top of the key", which is inside the lane, and it pulled every extracted player about 5 ft toward the basket. Check new positions against these lines.
- **The playbook PDFs are vector drawings.** `ingestion/vector_geometry.py` reads exact positions and arrows from them for free. Do not ask a model to estimate geometry that the PDF already contains.
- **Never edit `plays/*.yaml` by hand.** `ingestion/build_library.py` writes them, and the next build replaces your edit. Fix the parser, or add one line to `ingestion/play_corrections.yaml`, then rebuild. Positions are exact. About one action in fifty is still wrong, nearly always who a screen is for (`docs/play-geometry.md`).
- **`audit_plays` is not independent.** It uses the parser that wrote the files. To measure accuracy, have someone read pages without seeing the output.
- **A fresh clone has no stats.** The database is gitignored. The page then shows the commands to run. Missing data must stay `None` all the way to the page, never a default number.
- **Play-type stats count who finished, not who ran the play.** Draymond Green looks like he never runs a pick and roll, because Curry takes the shot. Use passes that led to a shot (`potential_ast`) to judge who handles the ball.
- **Do not compare raw rates between play types.** Cuts score 65% only because a cut is counted when the pass arrived. Compare players with the league at the same job.
- **Constants in `ml/play_probability.py` are measured.** After changing one, run `uv run python -m ml.check_estimates`. A larger defender effect feels right and tests worse.
- **stats.nba.com is unofficial and rate-limits.** Tests use synthetic data so they never depend on it.
- **`extract_plays.py` spends money on every page.** Ask before running more than about 20 pages, and set `--max-cost`.
- **Port 8000 is often taken by another project on this Mac.** `start.py` moves to the next free port. Leave the other server running.
- **The repo is public.** The two playbook PDFs are there by the owner's choice. Do not add other playbooks, or keys.

## Working agreements

- Branch from `main` and open pull requests against `main`, never against another branch. Stacked PRs have been lost here before. The owner merges.
- Ship docs with the change, in plain English, and say why. Decisions go in `docs/decisions.md`, and each folder's README says what belongs there.
- When status changes, update `docs/roadmap.md`. It records where the last session stopped.
