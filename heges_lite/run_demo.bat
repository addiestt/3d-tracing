@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Python virtual environment missing. Follow README.md setup first.
 pause
 exit /b 1
)
".venv\Scripts\python.exe" main.py --demo
if errorlevel 1 pause
