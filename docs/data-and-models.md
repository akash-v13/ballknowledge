# Data and models

## The database

One SQLite file, `db/nba_platform.db`. It is not in git because it is large and can be rebuilt. SQLite is a database in a single file with no server to run, which suits a project that one person runs on a laptop.

| Group | Tables | Holds |
|---|---|---|
| Reference | `teams`, `players`, `rosters` | Who exists and who plays where |
| Games | `games`, `play_by_play`, `game_lineups` | What happened, event by event, and who was on court |
| Possessions and tracking | `possession_events`, `tracking_moments` | Each possession's result, and player coordinates where available |
| Summaries | `lineup_stats`, `synergy_play_types`, `player_season_stats`, `pass_tracking` | Season numbers the models use |
| Shots and matchups | `shot_charts`, `player_matchups` | Where shots came from, and who guarded whom |
| Plays | `plays` | A copy of the YAML files for fast lookup |
| Video | `video_*` | Empty. Reserved for reading plays from video |

Two details matter when joining tables:

- **`lineup_key`** is the five player IDs, sorted and joined with `-`. It links `game_lineups`, `lineup_stats` and `possession_events`.
- **Source columns** (`play_type_source`, `source`) say where a row came from. Possessions from the pbpstats download are better than the ones we work out ourselves, so `derive_possessions.py` skips games that already have them unless you pass `--force`.

## Where the stats come from

| Source | Gives | Time per season |
|---|---|---|
| `nba_api` (public stats.nba.com pages) | Teams, rosters, play-type efficiency, lineup and season stats, recent games | about 1 minute |
| `shufinskiy/nba_data` on GitHub | Play-by-play, possessions, tracking, shots, matchups since 1996 | about 40 seconds after download |

Both are free. The first is unofficial, so it can change or slow you down without notice.

Checked on 2026-12-22: `nba_api` works for 2025-26 and 2026-27. The GitHub archive has everything for 2024-25. For 2025-26 it has play-by-play, shots and matchups, but not possessions or tracking. It has nothing for 2026-27 yet.

To load a season from the archive, put the files in `data/bulk/` and run:

```bash
# https://github.com/shufinskiy/nba_data/raw/main/datasets/{name}_{year}.tar.xz
# name: nbastatsv3, pbpstats, datanba, shotdetail, matchups.  year: 2024 means 2024-25.
uv run python -m ingestion.ingest_bulk --dataset all --season 2024-25
uv run python -m ingestion.derive_lineups --season 2024-25     # who was on court for each possession
uv run python -m ingestion.ingest_games --since auto --season 2024-25     # newer games
```

## The models

**Lineup rating** (`ml/lineup_model.py`). Predicts a five-man lineup's net rating, meaning points scored minus points allowed per 100 possessions. It uses XGBoost, which combines many small decision trees, on 19 numbers per player. Train it with `uv run python -m ml.lineup_model --season 2025-26`. Until then `/lineup/predict` returns a 503 error.

**Play-type suggestions** (`ml/play_recommender.py`). Ranks play types such as pick and roll or post-up by how efficiently these five players score with them.

**Named-play estimate** (`ml/play_probability.py`). Gives each of the five roles in a play a points-per-possession figure, then averages them, counting shooters more. For each role it uses the player's shot results from the matching zones when there are enough shots, otherwise their play-type efficiency, otherwise a league default of 1.0. If you name defenders, it adjusts for how well they defend.

It only looks at each role's action label. It ignores spacing, timing and the order of actions, so two very different plays with the same labels get the same number. Better geometry makes it possible to fix that.
