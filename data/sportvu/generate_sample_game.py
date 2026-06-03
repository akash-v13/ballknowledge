"""
Generates a realistic SportVU JSON game file matching the exact schema
used in 2016.NBA.Raw.SportVU.Game.Logs — based on documented schema from
multiple public analyses of this dataset.

Structure:
{
  "gameid": "...",
  "gamedate": "...",
  "events": [
    {
      "eventId": "1",
      "visitor": { "name": ..., "teamid": ..., "abbreviation": ..., "players": [...] },
      "home":    { "name": ..., "teamid": ..., "abbreviation": ..., "players": [...] },
      "moments": [
        [period, game_clock_ms, game_clock, shot_clock, null, [
          [team_id, player_id, x, y, z],  # ball has team_id=-1, player_id=-1, z=ball_height
          [team_id, player_id, x, y, 0],  # players have z=0
          ...  # 10 players + 1 ball = 11 entries
        ]],
        ...
      ]
    },
    ...
  ]
}
"""

import json
import random
import math

random.seed(42)

# --- Teams & Players (real 2015-16 rosters) ---
HOME_TEAM = {
    "name": "Chicago Bulls",
    "teamid": 1610612741,
    "abbreviation": "CHI",
    "players": [
        {"firstname": "Derrick", "lastname": "Rose",     "playerid": 201565, "position": "G", "jersey": "1"},
        {"firstname": "Jimmy",   "lastname": "Butler",   "playerid": 202710, "position": "G", "jersey": "21"},
        {"firstname": "Pau",     "lastname": "Gasol",    "playerid": 2200,   "position": "C", "jersey": "16"},
        {"firstname": "Nikola",  "lastname": "Mirotic",  "playerid": 1009007,"position": "F", "jersey": "44"},
        {"firstname": "E'Twaun", "lastname": "Moore",    "playerid": 202734, "position": "G", "jersey": "55"},
    ]
}

VISITOR_TEAM = {
    "name": "Detroit Pistons",
    "teamid": 1610612765,
    "abbreviation": "DET",
    "players": [
        {"firstname": "Reggie",  "lastname": "Jackson",  "playerid": 203084, "position": "G", "jersey": "1"},
        {"firstname": "Marcus",  "lastname": "Morris",   "playerid": 203112, "position": "F", "jersey": "13"},
        {"firstname": "Andre",   "lastname": "Drummond", "playerid": 203083, "position": "C", "jersey": "0"},
        {"firstname": "Tobias",  "lastname": "Harris",   "playerid": 202699, "position": "F", "jersey": "34"},
        {"firstname": "Kentavious","lastname":"Caldwell-Pope","playerid":203484,"position":"G","jersey":"5"},
    ]
}

# Court dimensions: 94ft x 50ft, origin at corner
COURT_X_MAX = 94.0
COURT_Y_MAX = 50.0

# Basket positions (full court)
BASKET_LEFT  = (5.25, 25.0)
BASKET_RIGHT = (88.75, 25.0)

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def distance(a, b):
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

def lerp(a, b, t):
    return a + (b - a) * t

def generate_player_path(start_x, start_y, num_moments, pattern="random_walk"):
    """Generate realistic player movement path."""
    path = [(start_x, start_y)]
    x, y = start_x, start_y
    vx, vy = random.uniform(-0.5, 0.5), random.uniform(-0.3, 0.3)

    for _ in range(num_moments - 1):
        if pattern == "cut":
            # accelerate toward basket
            tx, ty = BASKET_RIGHT
            dx, dy = tx - x, ty - y
            dist = max(distance((x,y),(tx,ty)), 0.1)
            vx = lerp(vx, (dx/dist) * 1.2, 0.15)
            vy = lerp(vy, (dy/dist) * 1.2, 0.15)
        elif pattern == "spot_up":
            # drift to corner
            tx = random.choice([3.0, 91.0])
            ty = random.choice([3.0, 47.0])
            dx, dy = tx - x, ty - y
            vx = lerp(vx, dx * 0.05, 0.1)
            vy = lerp(vy, dy * 0.05, 0.1)
        else:
            # random walk with damping
            vx += random.gauss(0, 0.15)
            vy += random.gauss(0, 0.15)
            vx *= 0.92
            vy *= 0.92

        x = clamp(x + vx, 1.0, COURT_X_MAX - 1.0)
        y = clamp(y + vy, 1.0, COURT_Y_MAX - 1.0)
        path.append((x, y))

    return path

def generate_ball_path(handler_path, num_moments, has_shot=False):
    """Ball follows the handler, with optional shot arc."""
    path = []
    shot_start = int(num_moments * 0.75) if has_shot else num_moments + 1

    for i, (hx, hy) in enumerate(handler_path):
        # ball slightly offset from handler hands
        bx = hx + random.gauss(0, 0.3)
        by = hy + random.gauss(0, 0.3)
        if has_shot and i >= shot_start:
            # arc toward basket
            t = (i - shot_start) / max(num_moments - shot_start, 1)
            basket_x, basket_y = BASKET_RIGHT
            bx = lerp(hx, basket_x, t)
            by = lerp(hy, basket_y, t)
            bz = 8.0 * math.sin(math.pi * t)  # arc height in feet
        else:
            bz = 3.0 + random.gauss(0, 0.2)   # dribble height

        path.append((clamp(bx,0,COURT_X_MAX), clamp(by,0,COURT_Y_MAX), max(0, bz)))

    return path

def generate_event(event_id, period, start_game_clock, duration_seconds,
                   home_team, visitor_team, play_type="pick_and_roll"):
    """
    Generate one event (possession) with realistic movement moments.
    Moments sampled at 25fps -> each moment = 0.04s = 40ms
    """
    FPS = 25
    num_moments = int(duration_seconds * FPS)
    has_shot = random.random() < 0.55  # 55% of possessions end in shot attempt

    home_players    = home_team["players"]
    visitor_players = visitor_team["players"]

    # Assign starting positions — offense on right side, defense covering
    # Home team on offense for even events, visitor for odd
    if event_id % 2 == 0:
        offense, off_tid = home_players, home_team["teamid"]
        defense, def_tid = visitor_players, visitor_team["teamid"]
    else:
        offense, off_tid = visitor_players, visitor_team["teamid"]
        defense, def_tid = home_players, home_team["teamid"]

    # Starting positions for offense (right-side half-court)
    off_starts = [
        (78.0, 25.0),  # PG at top of key
        (72.0, 40.0),  # SG wing left
        (72.0, 10.0),  # SF wing right
        (65.0, 42.0),  # PF corner left
        (65.0,  8.0),  # C corner right / post
    ]
    # Defense mirrors slightly inside offense
    def_starts = [
        (80.0, 25.0),
        (74.0, 38.0),
        (74.0, 12.0),
        (68.0, 40.0),
        (68.0, 10.0),
    ]

    # Movement patterns by play type
    patterns = {
        "pick_and_roll": ["cut", "random_walk", "spot_up", "spot_up", "cut"],
        "isolation":     ["random_walk", "spot_up", "spot_up", "spot_up", "random_walk"],
        "spot_up":       ["spot_up", "spot_up", "cut", "random_walk", "spot_up"],
        "transition":    ["cut", "cut", "cut", "random_walk", "random_walk"],
    }
    off_patterns = patterns.get(play_type, ["random_walk"] * 5)

    # Generate paths for all 10 players
    off_paths = [generate_player_path(sx, sy, num_moments, pat)
                 for (sx, sy), pat in zip(off_starts, off_patterns)]
    def_paths = [generate_player_path(sx, sy, num_moments, "random_walk")
                 for (sx, sy) in def_starts]

    # Ball follows PG (index 0 of offense)
    ball_path = generate_ball_path(off_paths[0], num_moments, has_shot)

    # Build moments array
    moments = []
    for i in range(num_moments):
        game_clock = start_game_clock - (i / FPS)
        if game_clock < 0:
            break
        shot_clock = max(0.0, 24.0 - (i / FPS))
        game_clock_ms = int(game_clock * 1000)

        # Ball entry: [team_id=-1, player_id=-1, x, y, z]
        bx, by, bz = ball_path[i]
        player_rows = [[-1, -1, round(bx, 2), round(by, 2), round(bz, 2)]]

        # Offense players
        for j, player in enumerate(offense):
            px, py = off_paths[j][i]
            player_rows.append([off_tid, player["playerid"],
                                 round(px, 2), round(py, 2), 0])

        # Defense players
        for j, player in enumerate(defense):
            px, py = def_paths[j][i]
            player_rows.append([def_tid, player["playerid"],
                                 round(px, 2), round(py, 2), 0])

        moments.append([
            period,
            game_clock_ms,
            round(game_clock, 2),
            round(shot_clock, 2),
            None,
            player_rows
        ])

    return {
        "eventId": str(event_id),
        "visitor": visitor_team,
        "home": home_team,
        "moments": moments
    }

def generate_game(num_events=20):
    events = []
    period = 1
    game_clock = 720.0  # 12 minutes per quarter in seconds

    play_types = ["pick_and_roll", "isolation", "spot_up", "transition"]

    for event_id in range(1, num_events + 1):
        duration = random.uniform(8, 22)
        play_type = random.choice(play_types)

        if game_clock < duration:
            period += 1
            game_clock = 720.0
            if period > 4:
                break

        event = generate_event(
            event_id, period, game_clock, duration,
            HOME_TEAM, VISITOR_TEAM, play_type
        )
        event["_meta"] = {"play_type": play_type, "duration": round(duration, 1)}
        events.append(event)
        game_clock -= duration

    return {
        "gameid": "0021500350",
        "gamedate": "12/18/2015",
        "events": events
    }

if __name__ == "__main__":
    print("Generating sample SportVU game file...")
    game = generate_game(num_events=25)
    with open("/home/claude/sample_game.json", "w") as f:
        json.dump(game, f)

    total_moments = sum(len(e["moments"]) for e in game["events"])
    print(f"  Events:   {len(game['events'])}")
    print(f"  Moments:  {total_moments:,}")
    print(f"  Est. rows (11 players/moment): {total_moments * 11:,}")
    print(f"  File size: {len(json.dumps(game)) / 1024:.1f} KB")
    print("Done -> sample_game.json")
