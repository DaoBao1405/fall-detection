@echo off
cd /d "%~dp0"
if not exist "%~dp0.venv\Scripts\python.exe" (
    echo Python environment not found: .venv
    pause
    exit /b 1
)
echo Starting webcam fall detection (30 FPS OpenVINO FP16 480 + Group-1 LSTM 53-dim + alarm + alert snapshots).
echo Press Q or Esc in the video window to stop.
"%~dp0.venv\Scripts\python.exe" -u "%~dp0scripts\launch_improved_webcam.py" %*
if errorlevel 1 pause
