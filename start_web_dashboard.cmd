@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Python .venv not found in this project folder.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" "src\web_dashboard.py" --port COM3
pause
