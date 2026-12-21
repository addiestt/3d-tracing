@echo off
cd /d "%~dp0"
if not exist ".venv_finger\Scripts\python.exe" (
  echo The isolated .venv_finger is missing. Open README.md for setup.
  pause
  exit /b 1
)
".venv_finger\Scripts\python.exe" finger_vfx.py --demo
if errorlevel 1 pause
