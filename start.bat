@echo off
REM Double-click launcher. Hands off to start.py which runs uvicorn + opens the browser.
cd /d "%~dp0"
py -3.14 start.py
REM If the server exits or errors, keep the window open so the message is readable.
pause
