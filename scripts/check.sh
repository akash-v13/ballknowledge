#!/usr/bin/env bash
# Everything a change must pass before it is pushed. CI runs this same file.
# Takes about 15 seconds and never touches the network or the real database.
set -uo pipefail
cd "$(dirname "$0")/.."

failed=()
uv run ruff check . || failed+=("lint")
uv run pytest -q -n 4 || failed+=("tests")

if ((${#failed[@]})); then
  echo "FAILED: ${failed[*]}" >&2
  exit 1
fi
echo "All checks passed."
