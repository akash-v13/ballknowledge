# ingestion

Everything that brings data in. Run each with `uv run python -m ingestion.<name>`, and add `--help` for options.

| Script | Does |
|---|---|
| `vector_geometry` | Reads exact positions and arrows from a playbook PDF. Free |
| `build_library` | Writes the files in `plays/`: geometry from the PDF, meaning from Claude, fixes from `play_corrections.yaml` |
| `extract_plays` | Asks Claude to read playbook pages. **Costs money.** Only needed for books that are scans |
| `audit_plays` | Compares the play files with the PDF, to catch hand edits and forgotten rebuilds |
| `load_plays` | Checks the play files and copies them into the database. A full load also drops plays whose file is gone |
| `ingest_reference`, `ingest_analytics`, `ingest_games` | Stats from stats.nba.com |
| `ingest_bulk` | Stats from downloaded archives in `data/bulk/` |
| `ingest_sportvu` | Player tracking from 2015-16 |
| `derive_lineups`, `derive_possessions` | Works out who was on court, and possessions, from play-by-play |

More: [play geometry](../docs/play-geometry.md), [data sources](../docs/data-and-models.md).
