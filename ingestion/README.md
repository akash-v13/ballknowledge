# ingestion

Everything that brings data in. Run each with `uv run python -m ingestion.<name>`, and add `--help` for options.

| Script | Does |
|---|---|
| `vector_geometry` | Reads exact positions and arrows from a playbook PDF. Free |
| `extract_plays` | Asks Claude to read playbook pages. **Costs money** |
| `audit_plays` | Scores the play files against the PDF |
| `load_plays` | Checks the play files and loads them into the database |
| `ingest_reference`, `ingest_analytics`, `ingest_games` | Stats from stats.nba.com |
| `ingest_bulk` | Stats from downloaded archives in `data/bulk/` |
| `ingest_sportvu` | Player tracking from 2015-16 |
| `derive_lineups`, `derive_possessions` | Works out who was on court, and possessions, from play-by-play |

More: [play geometry](../docs/play-geometry.md), [data sources](../docs/data-and-models.md).
