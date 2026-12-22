# db

`schema.sql` defines the tables and `database.py` holds every function that writes to them, so the rest of the code never builds its own inserts. `nba_platform.db` is created here on first use and stays out of git.

What the tables mean: [docs/data-and-models.md](../docs/data-and-models.md).
