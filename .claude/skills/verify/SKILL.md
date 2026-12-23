---
name: verify
description: Run the whiteboard app and check a change in a real browser. Use after changing frontend/, api/, start.py, play data or court geometry, because the unit tests do not run the page's JavaScript.
---

# Verify a change in the running app

1. Install and load the play library. Neither step needs the network after the first install.
   ```bash
   uv sync --all-extras
   uv run python -m ingestion.load_plays --strict
   ```
2. Start the server on a port you know is yours. Port 8000 often belongs to another project on this Mac, so do not test against it and do not stop whatever is using it.
   ```bash
   uv run start.py --port 8765 --no-browser      # run in the background
   curl -s localhost:8765/plays | head -c 200    # must list plays, not "Not Found"
   ```
3. Open `http://localhost:8765/` in a browser tool, or in headless Chrome:
   ```bash
   "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new \
     --user-data-dir="$(mktemp -d)" --window-size=1100,1700 --virtual-time-budget=4000 \
     --enable-logging=stderr --screenshot=/tmp/whiteboard.png http://localhost:8765/ 2>&1 | grep CONSOLE
   ```
   Any `CONSOLE` line with "Uncaught" is a failure.
4. Look at the screenshot. Two teams of five should show, then a ranked list, then a drawing with a chance to score. Without stats the page shows the commands to load them instead.
5. Exercise the thing you changed, plus one case that should fail (for example, put the same player on both sides: the results must disappear, not stay on screen).
6. For play data or diagram changes, put the drawing next to the same page of the PDF and compare them. Then run `uv run python -m ingestion.audit_plays`.
7. Stop the server you started.

Report what you saw, with the screenshot, not only that it ran.
