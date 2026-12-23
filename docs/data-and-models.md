# Data and models

## The database

One SQLite file, `db/nba_platform.db`. It is not in git because it is large and can be rebuilt. SQLite is a database in a single file with no server to run, which suits a project that one person runs on a laptop.

| Group | Tables | Holds |
|---|---|---|
| Reference | `teams`, `players`, `rosters` | Who exists and who plays where |
| Games | `games`, `play_by_play`, `game_lineups` | What happened, event by event, and who was on court |
| Possessions and tracking | `possession_events`, `tracking_moments` | Each possession's result, and player coordinates where available |
| Summaries | `lineup_stats`, `synergy_play_types`, `team_play_types`, `player_season_stats`, `pass_tracking` | Season numbers the models use |
| Shots and matchups | `shot_charts`, `player_matchups` | Where shots came from, and who guarded whom |
| Plays | `plays` | A copy of the YAML files for fast lookup |
| Video | `video_*` | Empty. Reserved for reading plays from video |

Three details matter when using these tables:

- **`lineup_key`** is the five player IDs, sorted and joined with `-`. It links `game_lineups`, `lineup_stats` and `possession_events`.
- **`synergy_play_types`** holds offence and defence. `poss` is how many possessions a row rests on, and `score_pct` how often they scored. Defence for cuts and putbacks exists only for teams.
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

**Play estimates** (`ml/play_probability.py`). Everything the page shows. See the next section.

## How a play is rated

The page answers two questions: how likely is this play to score with these five against those five, and which plays suit them best? "Score" means at least one point on the possession.

1. **Start from an average half-court possession**, which scores about 44% of the time. We do not start from the raw rate of each job. Cuts score 65% of the time, but only because a cut is counted when the pass got there. Ranked on raw rates, every team would be told to cut.
2. **Match players to roles by what they do.** Guards and wings can trade roles 1 to 3, and bigs can trade 4 and 5. A proven playmaker can start with the ball whatever his position. Among those choices, the app picks the best estimate. When it is too close to call, the better passer starts with the ball.
3. **Compare each option's player with the league at the same job.** Shai Gilgeous-Alexander's pick and rolls are compared with everyone's pick and rolls. Last season counts half, and 150 average possessions are mixed in, so a hot week is not mistaken for skill.
4. **Adjust for the defender.** Mostly half of his team's record against that job, plus a little of his own. Defender 1 guards attacker 1, and stays with him when roles change.
5. **Weigh the options.** An average player finishes half of the possessions as the first option, the second gets half of what is left, and so on. A player who passes more than most finishes fewer. What remains is the five's ordinary offence.

**Why playmakers need their own rule.** Play-type numbers count who *finished* a possession. When Draymond Green runs the action and Stephen Curry shoots, it is logged as Curry's. So Green shows only 25 pick and rolls, although he sets up more shots than any teammate. We read that from passes that led to a shot, from tracking data. Nine per 36 minutes makes a playmaker, because half of the league's regular pick-and-roll handlers reach that.

**No data means no number.** If nobody who could play the first option has done that job this season or last, the play shows "No data" and why. A missing second or third option is marked, and its share counts as ordinary offence.

Plays with the same players doing the same jobs in the same order get the same number, so the page lists them as one entry.

## How far to trust it

`uv run python -m ml.check_estimates` predicts one season from the two before it. Results on 2026-12-23:

| Season predicted | We said 42% and it was | We said 57% and it was | When we say a defender changes a result by 1 point, it changes by |
|---|---|---|---|
| 2024-25 (not used to choose anything) | 41.6% | 56.3% | 0.82 (give or take 0.29) |
| 2025-26 | 42.4% | 59.7% | 1.04 (give or take 0.32) |
| 2026-27 so far | 41.5% | 56.5% | 0.97 (give or take 0.50) |

- **Who has the ball matters far more than who guards him.** Defenders typically move a result by 1.5%. Their own numbers barely repeat from one season to the next, so a famous stopper changes less than you might expect.
- **The split between options is an assumption.** Nobody publishes it. Giving the first option 35% or 65% instead of 50% keeps about 90 of the top 100 plays and moves the chances by 0.3 points. How much more a player passes than average is measured, but its effect on a play is part of the same assumption.
- **The estimate for a whole play has never been tested**, because no public data says which play a team ran. The test above covers its parts: players, jobs and defenders.
- **It ignores** spacing, timing, the quality of the screens and passes, and how well a team knows the play. Treat plays within about 1% of each other as equal.
