@echo off
cd /d "%~dp0"
if not exist ".venv_finger\Scripts\python.exe" (
 echo Missing .venv_finger. See README.md
 pause
 exit /b 1
)
".venv_finger\Scripts\python.exe" -m unittest discover -s tests -p "test_core.py" -v
if errorlevel 1 pause
".venv_finger\Scripts\python.exe" -m unittest discover -s tests -p "test_*v11.py" -v
if errorlevel 1 pause
