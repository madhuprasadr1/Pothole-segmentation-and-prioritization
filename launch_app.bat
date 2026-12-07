@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" src\app.py --open %*
) else (
    python src\app.py --open %*
)
pause
