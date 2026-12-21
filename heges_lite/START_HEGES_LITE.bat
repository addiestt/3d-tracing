@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Your original .venv is missing. Open README.md for setup.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" heges_launcher.py
if errorlevel 1 pause
