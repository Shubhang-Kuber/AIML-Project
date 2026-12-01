@echo off
REM Double-click or run: run_demo.bat   (add --full to regenerate synthetic data, ~5 min)
cd /d "%~dp0"
set "PY=C:\Shubhang Kuber\Engineering 2024-2028\Projects\2nd Year Projects\fem-net\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" run_demo.py %*
pause
