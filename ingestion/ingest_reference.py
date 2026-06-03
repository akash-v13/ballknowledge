"""
ingestion/ingest_reference.py — Seed teams and players (L1 reference data).

Run once per season (or when rosters change):
    python -m ingestion.ingest_reference --season 2023-24

nba_api endpoints used:
    CommonTeamRoster  → teams + rosters per team
    CommonAllPlayers  → master player registry
"""

import argparse
import json
import logging
import sys
import pathlib

# Allow running from project root
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from db.database import get_connection, init_db, upsert_player
from ingestion.utils import rate_limited_call

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

# NBA team IDs — all 30 franchises
ALL_TEAM_IDS = [
    1610612737, 1610612738, 1610612739, 1610612740, 1610612741,
    1610612742, 1610612743, 1610612744, 1610612745, 1610612746,
    1610612747, 1610612748, 1610612749, 1610612750, 1610612751,
    1610612752, 1610612753, 1610612754, 1610612755, 1610612756,
    1610612757, 1610612758, 1610612759, 1610612760, 1610612761,
    1610612762, 1610612763, 1610612764, 1610612765, 1610612766,
]


def _parse_height(height_str: str | None) -> int | None:
    """Convert '6-5' → 77 (inches), or None if unparseable."""
    if not height_str:
        return None
    parts = str(height_str).split("-")
    if len(parts) == 2:
        try:
            return int(parts[0]) * 12 + int(parts[1])
        except ValueError:
            pass
    return None


def ingest_all_players(conn, season: str) -> dict[int, dict]:
    """
    Fetch and upsert the master player registry via CommonAllPlayers.
    Returns a dict of player_id -> row for downstream use.
    """
    from nba_api.stats.endpoints import commonallplayers

    logger.info("Fetching CommonAllPlayers for season %s …", season)
    endpoint = rate_limited_call(
        commonallplayers.CommonAllPlayers,
        is_only_current_season=0,
        season=season,
    )
    df = endpoint.get_data_frames()[0]

    players: dict[int, dict] = {}
    for _, row in df.iterrows():
        player_id = int(row["PERSON_ID"])
        # Split display_first_last: 'LeBron James' -> first='LeBron', last='James'
        name_parts = str(row.get("DISPLAY_FIRST_LAST", "")).split(" ", 1)
        first = name_parts[0] if len(name_parts) > 0 else ""
        last  = name_parts[1] if len(name_parts) > 1 else ""

        record = {
            "player_id": player_id,
            "first_name": first,
            "last_name":  last,
            "is_active":  int(str(row.get("ROSTERSTATUS", "0")) == "1"),
            "height_in":  None,
            "weight_lb":  None,
            "position":   None,
        }
        upsert_player(conn, record)
        players[player_id] = record

    logger.info("Upserted %d players", len(players))
    return players


def ingest_team_rosters(conn, season: str) -> None:
    """
    Iterate all 30 teams, fetch CommonTeamRoster, upsert teams + rosters.
    Also enriches players with height/weight/position from roster data.
    """
    from nba_api.stats.endpoints import commonteamroster

    logger.info("Fetching rosters for all 30 teams — season %s …", season)

    for team_id in ALL_TEAM_IDS:
        logger.info("  team_id=%d …", team_id)
        try:
            endpoint = rate_limited_call(
                commonteamroster.CommonTeamRoster,
                team_id=team_id,
                season=season,
            )
        except Exception as exc:
            logger.error("Failed to fetch roster for team %d: %s", team_id, exc)
            continue

        dfs = endpoint.get_data_frames()
        roster_df = dfs[0]   # player rows

        # Team identity (abbreviation, full_name, conference, division) is
        # seeded from the canonical NBA_TEAMS table at init_db time. The
        # nba_api CommonTeamRoster info_df uses different column names that
        # silently produced empty strings here, clobbering the seed. We rely
        # on the seed instead.

        # Upsert roster rows + enrich players
        for _, p in roster_df.iterrows():
            player_id = int(p["PLAYER_ID"])

            # Enrich player with physical attributes if present
            def _safe_int(val):
                try:
                    if val is None or (isinstance(val, float) and val != val):
                        return None  # NaN check via self-inequality
                    return int(val)
                except (ValueError, TypeError):
                    return None

            record = {
                "player_id": player_id,
                "first_name": str(p.get("PLAYER", "")).split(" ", 1)[0],
                "last_name":  str(p.get("PLAYER", "")).split(" ", 1)[-1],
                "is_active":  1,
                "height_in":  _parse_height(p.get("HEIGHT")),
                "weight_lb":  _safe_int(p.get("WEIGHT")),
                "position":   str(p.get("POSITION", ""))[:1] or None,
            }
            upsert_player(conn, record)

            # Upsert roster record
            conn.execute(
                """
                INSERT INTO rosters (player_id, team_id, season, jersey_number)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(player_id, team_id, season) DO UPDATE SET
                    jersey_number = excluded.jersey_number
                """,
                (player_id, team_id, season, str(p.get("NUM", ""))),
            )

    logger.info("Roster ingestion complete for season %s", season)


def run(season: str) -> None:
    init_db()
    with get_connection() as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            ingest_all_players(conn, season)
            ingest_team_rosters(conn, season)
            conn.commit()
            logger.info("Reference data ingestion complete ✓")
        except Exception:
            conn.rollback()
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest NBA reference data")
    parser.add_argument("--season", default="2023-24", help="Season e.g. 2023-24")
    args = parser.parse_args()
    run(args.season)
