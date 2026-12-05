@echo off
cd /d "%~dp0"
echo Starting webcam fall detection. Press Q or Esc in the video window to stop.
"%~dp0.venv\Scripts\python.exe" -u -m falldet.demo --run runs/i3_s5_cam01_motion_aug_ws/f0 --source 0 --weights yolo11n-pose.pt --device cpu
if errorlevel 1 pause
