@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo The environment is not installed yet.
    echo First run setup_teacher.cmd
    pause
    exit /b 1
)

set "ESP_PORT=COM3"
set /p "ESP_PORT=ESP32 COM port [COM3]: "
if "%ESP_PORT%"=="" set "ESP_PORT=COM3"

echo.
echo Starting collection on %ESP_PORT%...
".venv\Scripts\python.exe" "src\collect_class_test.py" --port "%ESP_PORT%"

echo.
echo Program finished.
pause
