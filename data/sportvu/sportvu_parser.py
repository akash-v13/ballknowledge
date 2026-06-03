"""
SportVU Game File Parser
Parses the NBA 2015-16 SportVU JSON format into structured DataFrames.
Designed to work with real 7z-extracted JSON files OR the sample generator.
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path

# ── Court constants (feet) ──────────────────────────────────────────────────
COURT_LENGTH = 94.0
COURT_WIDTH  = 50.0
BASKET_LEFT  = (5.25, 25.0)
BASKET_RIGHT = (88.75, 25.0)

BALL_PLAYER_ID = -1


class SportVUGame:
    """
    Parses a SportVU JSON file and exposes clean DataFrames.

    Usage:
        game = SportVUGame("path/to/game.json")
        game.summary()

        moments_df  = game.moments_df     # one row per player per moment
        events_df   = game.events_df      # event-level metadata
        players_df  = game.players_df     # roster info
    """

    def __init__(self, path: str):
        self.path = Path(path)
        with open(self.path) as f:
            raw = json.load(f)

        self.game_id   = raw.get("gameid", "unknown")
        self.game_date = raw.get("gamedate", "unknown")
        self._raw_events = raw["events"]

        self._parse_rosters()
        self._parse_moments()

    # ── Parsing ─────────────────────────────────────────────────────────────

    def _parse_rosters(self):
        """Extract player/team info from first event (consistent across events)."""
        first = self._raw_events[0]
        rows = []
        for side in ("home", "visitor"):
            team = first[side]
            for p in team["players"]:
                rows.append({
                    "player_id":   p["playerid"],
                    "first_name":  p["firstname"],
                    "last_name":   p["lastname"],
                    "full_name":   f"{p['firstname']} {p['lastname']}",
                    "jersey":      p.get("jersey", ""),
                    "position":    p.get("position", ""),
                    "team_id":     team["teamid"],
                    "team_name":   team["name"],
                    "team_abbr":   team["abbreviation"],
                    "side":        side,
                })
        self.players_df = pd.DataFrame(rows).set_index("player_id")

    def _parse_moments(self):
        """
        Flatten all moments across all events into a single DataFrame.

        Moment structure (each item in event['moments']):
          [period, game_clock_ms, game_clock, shot_clock, null, [
              [team_id, player_id, x, y, z],  <- ball (team_id=-1, player_id=-1)
              [team_id, player_id, x, y, 0],  <- player
              ... x10 players
          ]]
        """
        records = []
        event_meta = []

        for event in self._raw_events:
            event_id  = int(event["eventId"])
            play_type = event.get("_meta", {}).get("play_type", "unknown")
            n_moments = len(event["moments"])

            event_meta.append({
                "event_id":  event_id,
                "play_type": play_type,
                "n_moments": n_moments,
                "duration_s": round(n_moments / 25.0, 2),
            })

            for moment in event["moments"]:
                period         = moment[0]
                game_clock_ms  = moment[1]
                game_clock     = moment[2]
                shot_clock     = moment[3]
                player_data    = moment[5]

                for entry in player_data:
                    team_id, player_id, x, y, z = entry
                    is_ball = (player_id == BALL_PLAYER_ID)

                    records.append({
                        "event_id":     event_id,
                        "period":       period,
                        "game_clock":   game_clock,
                        "shot_clock":   shot_clock,
                        "game_clock_ms":game_clock_ms,
                        "team_id":      team_id,
                        "player_id":    player_id,
                        "x":            x,
                        "y":            y,
                        "z":            z,           # ball height; 0 for players
                        "is_ball":      is_ball,
                    })

        self.moments_df = pd.DataFrame(records)
        self.events_df  = pd.DataFrame(event_meta)

        # Add player names (left join — ball rows get NaN)
        self.moments_df = self.moments_df.join(
            self.players_df[["full_name", "position", "team_abbr", "side"]],
            on="player_id",
            how="left"
        )
        self.moments_df.loc[self.moments_df["is_ball"], "full_name"] = "Ball"

    # ── Derived metrics ──────────────────────────────────────────────────────

    def player_distance_traveled(self, event_id: int = None) -> pd.DataFrame:
        """Total distance traveled per player (in feet), optionally per event."""
        df = self.moments_df[~self.moments_df["is_ball"]].copy()
        if event_id is not None:
            df = df[df["event_id"] == event_id]

        df = df.sort_values(["event_id", "player_id", "game_clock"], ascending=[True, True, False])

        df["dx"] = df.groupby(["event_id", "player_id"])["x"].diff().fillna(0)
        df["dy"] = df.groupby(["event_id", "player_id"])["y"].diff().fillna(0)
        df["step"] = np.sqrt(df["dx"]**2 + df["dy"]**2)

        group_cols = ["player_id", "full_name", "team_abbr", "position"]
        if event_id is None:
            group_cols = ["event_id"] + group_cols

        result = df.groupby(group_cols)["step"].sum().reset_index()
        result = result.rename(columns={"step": "distance_ft"})
        result["distance_ft"] = result["distance_ft"].round(2)
        return result.sort_values("distance_ft", ascending=False)

    def player_spacing(self, event_id: int, moment_index: int = 0) -> pd.DataFrame:
        """
        Pairwise distances between all players on court at a given moment.
        Useful for measuring offensive spacing.
        """
        df = self.moments_df[
            (self.moments_df["event_id"] == event_id) &
            (~self.moments_df["is_ball"])
        ].copy()

        moment_clocks = df["game_clock"].unique()
        if moment_index >= len(moment_clocks):
            moment_index = 0
        clock = sorted(moment_clocks, reverse=True)[moment_index]

        snap = df[df["game_clock"] == clock][["full_name", "x", "y"]].reset_index(drop=True)
        rows = []
        for i in range(len(snap)):
            for j in range(i+1, len(snap)):
                a, b = snap.iloc[i], snap.iloc[j]
                dist = round(np.sqrt((a.x - b.x)**2 + (a.y - b.y)**2), 2)
                rows.append({"player_a": a.full_name, "player_b": b.full_name, "distance_ft": dist})
        return pd.DataFrame(rows).sort_values("distance_ft")

    def ball_trajectory(self, event_id: int) -> pd.DataFrame:
        """Ball X/Y/Z positions over time for a given event."""
        return self.moments_df[
            (self.moments_df["event_id"] == event_id) &
            (self.moments_df["is_ball"])
        ][["game_clock", "shot_clock", "x", "y", "z"]].sort_values("game_clock", ascending=False).reset_index(drop=True)

    def lineup_snapshot(self, event_id: int, moment_index: int = 0) -> pd.DataFrame:
        """All 10 player positions at a given moment in the event."""
        df = self.moments_df[
            (self.moments_df["event_id"] == event_id) &
            (~self.moments_df["is_ball"])
        ]
        moment_clocks = sorted(df["game_clock"].unique(), reverse=True)
        if moment_index >= len(moment_clocks):
            moment_index = 0
        clock = moment_clocks[moment_index]

        return df[df["game_clock"] == clock][
            ["full_name", "team_abbr", "position", "side", "x", "y"]
        ].reset_index(drop=True)

    # ── Summary ──────────────────────────────────────────────────────────────

    def summary(self):
        n_moments = len(self.moments_df)
        n_events  = len(self.events_df)
        n_players = len(self.players_df)
        n_player_rows = len(self.moments_df[~self.moments_df["is_ball"]])

        print("=" * 55)
        print(f"  SportVU Game: {self.game_id}  ({self.game_date})")
        print("=" * 55)
        print(f"  Events (possessions): {n_events}")
        print(f"  Total moment rows:    {n_moments:,}  (players + ball)")
        print(f"  Player rows only:     {n_player_rows:,}")
        print(f"  Unique players:       {n_players}")
        print(f"  Periods in data:      {sorted(self.moments_df['period'].unique())}")
        print()
        print("  Teams:")
        pdf = self.players_df.reset_index()
        for team_name, group in pdf.groupby("team_name"):
            print(f"    {group.iloc[0]['team_abbr']}  {team_name}  ({len(group)} players)")
        print()
        print("  Events by play type:")
        print(self.events_df["play_type"].value_counts().to_string())
        print()
        print("  Moment schema (moments_df columns):")
        print(f"    {list(self.moments_df.columns)}")
        print("=" * 55)


if __name__ == "__main__":
    game = SportVUGame("/home/claude/sample_game.json")
    game.summary()

    print("\n--- EVENT TABLE (first 5) ---")
    print(game.events_df.head(5).to_string(index=False))

    print("\n--- ROSTER ---")
    print(game.players_df[["full_name","position","jersey","team_abbr","side"]].to_string())

    print("\n--- MOMENTS SAMPLE (first 8 rows, event 1) ---")
    e1 = game.moments_df[game.moments_df["event_id"] == 1].head(8)
    print(e1[["event_id","period","game_clock","shot_clock","full_name","team_abbr","x","y","z","is_ball"]].to_string(index=False))

    print("\n--- BALL TRAJECTORY (event 1, first 10 moments) ---")
    print(game.ball_trajectory(1).head(10).to_string(index=False))

    print("\n--- LINEUP SNAPSHOT (event 1, moment 0) ---")
    print(game.lineup_snapshot(1, moment_index=0).to_string(index=False))

    print("\n--- PLAYER SPACING (event 1) ---")
    print(game.player_spacing(1).to_string(index=False))

    print("\n--- DISTANCE TRAVELED (event 1) ---")
    print(game.player_distance_traveled(event_id=1).to_string(index=False))

    print("\n--- DISTANCE TRAVELED (all events, top 8) ---")
    print(game.player_distance_traveled().head(8).to_string(index=False))
