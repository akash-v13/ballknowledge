# tests

`scripts/check.sh` runs all of these in about 15 seconds. For one file: `uv run pytest tests/test_plays.py`.

Tests use made-up data in temporary databases. They never call the NBA site or Claude. The geometry tests read the playbook PDFs and are skipped if those are missing.

`test_app_shell.py` checks the page's structure but does not run its JavaScript.
