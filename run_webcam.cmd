@echo off
cd /d "%~dp0"
if not exist "%~dp0.venv\Scripts\python.exe" (
    echo Python environment not found: .venv
    pause
    exit /b 1
)
echo Starting webcam fall detection with observation quality checks.
echo A trusted 3.3-second pose window is required after startup or pose loss.
echo Press Q or Esc in the video window to stop.
"%~dp0.venv\Scripts\python.exe" -u "%~dp0scripts\launch_quality_webcam.py" %*
if errorlevel 1 pause
