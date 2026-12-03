@echo off
setlocal
cd /d "%~dp0"
py -3.12 scripts\setup_project.py --launch
if errorlevel 1 (
    echo Setup stopped. Read the error above and README.md.
    pause
    exit /b 1
)
