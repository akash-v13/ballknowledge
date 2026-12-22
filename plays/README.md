# plays

One YAML file per play, in a folder per team. `_taxonomy.yaml` describes common patterns such as pin down and Chicago, and is added to the extraction prompt. Files starting with `_` are not loaded as plays.

**Do not edit these files by hand.** `ingestion/build_library.py` writes them, and the next build replaces any change. To fix a play, see [how the library is built](../docs/play-geometry.md#how-the-library-is-built).

Each frame has a sentence, five players, what they do in order, and `ball`, the player who starts with it. An action can have `via`, the points its drawn curve passes through. `roles` and `shooters` are Claude's judgement. Everything else is read from the page.

Positions are in feet. `x: 94` is the baseline under the basket and `x: 47` is half court. `y: 0` is the left sideline as printed and `y: 50` the right.
