# How to write the meaning of a play

This is the brief Claude follows when the play library is rebuilt. `build_library export`
writes numbered batches; each has a text file with the exact marks and one or more
pictures of the same pages. The text is right about positions. Your job is what the
play is *for*.

For each play, write one entry keyed by its id:

```json
{
  "atl_bob_3_weak_2018_19": {
    "description": "3 screens for 4 diving to the rim, then comes off 2's screen to the weak-side corner for the inbound pass and a shot.",
    "roles": [
      ["Spotup", "Inbounds, then hits 3 in the weak-side corner"],
      ["Cut", "Clears to the far block and screens for 3"],
      ["OffScreen", "Screens for 4, then uses 2's screen to reach the corner"],
      ["Cut", "Dives to the rim off 3's screen"],
      ["Spotup", "Clears to the strong-side corner"]
    ],
    "shooters": [3, 4],
    "doubts": []
  }
}
```

## description

One or two plain sentences, at most 45 words. Say who does what in order and what shot
it leads to. Use player numbers. Only describe what is drawn or written in the caption.
A play's name is a label, not evidence.

## roles

Exactly five entries, for players 1 to 5 in order: `[action, short phrase]`. The phrase
is at most 12 words and starts with a verb.

The action answers: **if this player finished the play, how would Synergy log it?** The
last real chance the play gives them decides, not the first.

| Action | When |
|---|---|
| `PRBallHandler` | Dribbles off a ball screen |
| `Handoff` | **Receives** a handoff and attacks or shoots. Never the giver |
| `PRRollMan` | Screens **for the ball handler**, or gives a handoff, whether or not a roll or pop is drawn |
| `Postup` | Is fed on the block, or crosses the lane to be fed there |
| `OffScreen` | Runs off a screen away from the ball and finishes outside, even if the pass goes elsewhere |
| `Cut` | Moves to the rim without the ball, including off a back screen or for a lob |
| `Isolation` | Attacks one on one with no screen or handoff |
| `Transition` | Scores on the run before the defence is set. Full-court diagrams only |
| `OffRebound` | Only if the page says so |
| `Spotup` | Everyone else on the perimeter: spacers, passers, inbounders |

A player who only screens **away from the ball**, or stands still, gets no action of their
own. Go by where they finish: `Spotup` in a corner, wing, slot or the top, `Cut` anywhere
inside.

Each play in the text ends with a `guess` line that applies these rules to the arrows.
It is right about nine times in ten. Check it against the picture and the caption, and
change it when:

- the caption or name says what the play is for, such as "Punch" or "post" (`Postup`) or
  "ISO" (`Isolation`), and the drawing agrees
- the arrow it rests on is one of your doubts
- the player's last movement only clears space, so an earlier chance is the real one

## shooters

One to three player numbers, most likely first. The first is the player the play is
built to free: usually whoever gets the last pass, handoff or drive to a scoring spot.
Add others only when they are a real option.

## doubts

Compare the text with the picture. If an arrow is credited to the wrong player, or a
screen is for somebody else, add an entry. Copy the sentence exactly:

```json
{"frame": 2, "was": "5 screens for 3 at the left wing", "target": 1, "why": "bar is on 1's dribble"}
```

Use `"actor"` for the wrong doer and `"target"` for the wrong receiver, or both. This covers
screens, passes, handoffs and cuts. Add a doubt only when
the picture clearly shows it, and write the description and roles as the picture shows.
Do not report positions, wording, order, or a page that contradicts itself.
