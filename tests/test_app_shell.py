"""The page and the launcher: things that broke without any test noticing."""

import re
import socket

import pytest

import start
from api.main import FRONTEND_DIR

PAGE = (FRONTEND_DIR / "whiteboard.html").read_text(encoding="utf-8")


def test_script_runs_after_every_element_it_looks_up():
    """The script used to sit above the named-play panel, so it crashed on load
    and took the lineup builder and the play picker down with it."""
    script_at = PAGE.index("<script>")
    looked_up = set(re.findall(r"getElementById\('([\w-]+)'\)", PAGE[script_at:]))
    drawn_later = {"arrows", "players", "ball"}      # created by drawCourtBase()
    for element_id in looked_up - drawn_later:
        assert 0 <= PAGE.find(f'id="{element_id}"') < script_at, f"#{element_id} is missing or below the script"


def test_page_uses_the_server_that_served_it():
    assert "location.origin" in PAGE


def test_launcher_skips_a_port_another_app_is_using():
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        taken = other.getsockname()[1]
        assert start.pick_port(taken) != taken


def test_launcher_gives_up_clearly(monkeypatch):
    monkeypatch.setattr(start, "_in_use", lambda port: True)
    with pytest.raises(SystemExit, match="No free port"):
        start.pick_port(9000, tries=3)
