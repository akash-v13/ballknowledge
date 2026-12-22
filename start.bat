@echo off
REM Double-click launcher for Windows. Needs uv: https://docs.astral.sh/uv/
cd /d "%~dp0"
uv run start.py
REM Keep the window open if the server stops, so the message is readable.
pause
