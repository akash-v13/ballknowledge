# api

The FastAPI server. `main.py` starts it and serves the whiteboard at `/`. `deps.py` opens the database and keeps loaded models in memory. `schemas.py` defines what requests and responses look like. Each file in `routers/` covers one subject.

With the app running, `/docs` lists every endpoint and lets you try it.

It accepts requests from any website, which is fine on your own machine. Restrict that before putting it on the internet.
