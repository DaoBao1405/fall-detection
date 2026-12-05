@echo off
cd /d "%~dp0"
echo Restoring webcam baseline: webcam_before_quality_20261127_145015
"%~dp0.venv\Scripts\python.exe" "%~dp0scripts\restore_webcam_baseline.py" --snapshot "%~dp0backups\webcam_before_quality_20261127_145015" --restore
if errorlevel 1 pause
