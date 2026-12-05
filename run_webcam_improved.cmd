@echo off
cd /d "%~dp0"
if not exist "%~dp0.venv\Scripts\python.exe" (
    echo Python environment not found: .venv
    pause
    exit /b 1
)
echo Starting IMPROVED webcam fall detection (Ensemble LSTM+Transformer, grace period, smooth window, EMA/hysteresis).
echo Press Q or Esc in the video window to stop.
"%~dp0.venv\Scripts\python.exe" -u "%~dp0scripts\launch_improved_webcam.py" %*
if errorlevel 1 pause
