@echo off
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" -u "%~dp0scripts\launch_improved_webcam.py" --check-all
pause
