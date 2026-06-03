"""
ingestion/utils.py — Shared utilities for all ingestion scripts.

Provides:
  - rate_limited_call()   safe nba_api wrapper with retry + backoff
  - parse_clock()         ISO 8601 clock string → seconds float
  - make_lineup_key()     list of player IDs → sorted dash-joined string
  - Checkpoint            file-backed resume state for long runs
"""

import json
import logging
import pathlib
import re
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Rate-limited nba_api caller
# ---------------------------------------------------------------------------

_DEFAULT_DELAY  = 0.6   # seconds between calls (NBA stats rate limit ~100/min)
_DEFAULT_RETRY  = 3     # max retries on transient failure
_DEFAULT_BACKOFF = 2.0  # exponential backoff multiplier


def rate_limited_call(
    fn: Callable,
    *args,
    delay: float = _DEFAULT_DELAY,
    max_retries: int = _DEFAULT_RETRY,
    backoff: float = _DEFAULT_BACKOFF,
    **kwargs,
) -> Any:
    """
    Call an nba_api endpoint function with retry and rate limiting.

    Args:
        fn:          nba_api endpoint constructor (e.g. TeamGameLog)
        *args:       positional args forwarded to fn
        delay:       sleep before each call (seconds)
        max_retries: number of retry attempts on exception
        backoff:     multiplier applied to delay after each failure
        **kwargs:    keyword args forwarded to fn

    Returns:
        The result of fn(*args, **kwargs)

    Raises:
        Last exception if all retries are exhausted.
    """
    attempt = 0
    current_delay = delay
    last_exc: Exception | None = None

    while attempt <= max_retries:
        try:
            time.sleep(current_delay)
            result = fn(*args, **kwargs)
            return result
        except Exception as exc:
            last_exc = exc
            attempt += 1
            if attempt > max_retries:
                break
            wait = current_delay * (backoff ** attempt)
            logger.warning(
                "nba_api call %s failed (attempt %d/%d): %s — retrying in %.1fs",
                getattr(fn, "__name__", fn),
                attempt,
                max_retries,
                exc,
                wait,
            )
            time.sleep(wait)

    raise RuntimeError(
        f"nba_api call failed after {max_retries} retries"
    ) from last_exc


# ---------------------------------------------------------------------------
# Clock parsing
# ---------------------------------------------------------------------------

_CLOCK_RE = re.compile(r"PT(?:(\d+)M)?(?:([\d.]+)S)?")


def parse_clock(clock_str: str | None) -> float | None:
    """
    Convert ISO 8601 duration string to total seconds remaining.

    Examples:
        'PT07M14.00S' -> 434.0
        'PT00M30.50S' -> 30.5
        'PT12M00.00S' -> 720.0
        None          -> None
    """
    if not clock_str:
        return None
    m = _CLOCK_RE.match(clock_str)
    if not m:
        logger.debug("Unparseable clock string: %r", clock_str)
        return None
    minutes = float(m.group(1) or 0)
    seconds = float(m.group(2) or 0)
    return minutes * 60 + seconds


# ---------------------------------------------------------------------------
# Lineup key
# ---------------------------------------------------------------------------

def make_lineup_key(player_ids: list[int]) -> str:
    """
    Produce a stable, sortable lineup key from a list of player IDs.

    Example: [202710, 201565, 2200] -> '2200-201565-202710'
    """
    return "-".join(str(pid) for pid in sorted(player_ids))


# ---------------------------------------------------------------------------
# Checkpoint — file-backed resume state
# ---------------------------------------------------------------------------

class Checkpoint:
    """
    Persist and restore progress for long-running ingestion runs.

    Usage:
        cp = Checkpoint('lineups_2023-24.json')
        done = cp.get('processed_game_ids', default=set())
        ...
        cp.set('processed_game_ids', done)
        cp.save()
    """

    def __init__(self, path: str | pathlib.Path):
        self.path = pathlib.Path(path)
        self._state: dict = {}
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                with open(self.path) as f:
                    raw = json.load(f)
                # Convert any lists that were sets back to sets where needed
                self._state = raw
                logger.info("Checkpoint loaded from %s", self.path)
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("Could not load checkpoint %s: %s", self.path, exc)
                self._state = {}

    def get(self, key: str, default: Any = None) -> Any:
        return self._state.get(key, default)

    def set(self, key: str, value: Any) -> None:
        # Convert sets to lists for JSON serialisation
        if isinstance(value, set):
            value = list(value)
        self._state[key] = value

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(self._state, f, indent=2)
        logger.debug("Checkpoint saved to %s", self.path)
