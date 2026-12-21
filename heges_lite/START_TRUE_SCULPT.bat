@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Missing .venv in this project folder. Copy this patch into your EXISTING heges_lite project.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" scanner_host.py
if errorlevel 1 pause
