# BallKnowledge

An NBA play library, a stats warehouse, and a whiteboard that suggests plays for a lineup.

- **Plays.** About 1,000 plays from two playbooks (the 2018-19 league book and the 2022-23 Lakers), each stored as player positions and actions in feet.
- **Stats.** A SQLite database of possessions, shots, lineups and play-type efficiency, filled from public NBA data.
- **App.** A FastAPI server and a one-page whiteboard. Pick five players, see which play types suit them, and step through named plays.

> **Status, December 2026:** the project is being revived. The app and stats pipeline work, and the play library has been rebuilt from the PDFs (1,039 plays). The points-per-possession estimates are still rough. See [docs/roadmap.md](docs/roadmap.md).

## Run it

You need [uv](https://docs.astral.sh/uv/), which installs Python and everything else.

```bash
uv sync --all-extras                         # install
uv run python -m ingestion.load_plays        # load the play library into the database
uv run start.py                              # start the app and open the browser
```

The app uses port 8000, or the next free port if something else has it. On Windows, double-click `start.bat`.

At this point plays can be browsed, but there are no player stats yet. To add a season (about a minute, needs internet):

```bash
uv run python -m ingestion.ingest_reference --season 2026-27    # teams, players, rosters
uv run python -m ingestion.ingest_analytics --season 2026-27    # play-type efficiency, lineups, season stats
```

The app starts on the newest season you have loaded. Early in a season the numbers rest on few games, so load the previous season too and compare. Shots, possessions and tracking come from a separate download, described in [docs/data-and-models.md](docs/data-and-models.md).

## Check a change

```bash
scripts/check.sh        # lint and all tests, about 15 seconds
```

## Find your way around

| Folder | What is in it |
|---|---|
| [api/](api/README.md) | The web server and its endpoints |
| [db/](db/README.md) | Database layout and the functions that write to it |
| [frontend/](frontend/README.md) | The whiteboard page |
| [ingestion/](ingestion/README.md) | Everything that brings data in: stats, playbook PDFs, play files |
| [ml/](ml/README.md) | Lineup and play models |
| [plays/](plays/README.md) | The play library, one file per play |
| [data/](data/README.md) | Where raw downloads and playbooks go |
| [tests/](tests/README.md) | Tests |
| [scripts/](scripts/README.md) | The check script |
| [docs/](docs/README.md) | How things work, decisions and the roadmap |
