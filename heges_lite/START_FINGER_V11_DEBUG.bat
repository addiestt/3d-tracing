@echo off
cd /d "%~dp0"
if not exist ".venv_finger\Scripts\python.exe" (
 echo Missing .venv_finger. See README.md
 pause
 exit /b 1
)
".venv_finger\Scripts\python.exe" finger_vfx.py --debug
if errorlevel 1 pause
