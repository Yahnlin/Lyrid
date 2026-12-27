@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
title Lyrid Debug Console

set "ROOT=%~dp0"
set "PY=%ROOT%.venv\Scripts\python.exe"

if not exist "%PY%" (
    echo [Lyrid] Virtual environment not found: "%PY%"
    echo [Lyrid] Please run "uv sync" in the project root first.
    pause
    exit /b 1
)

echo [Lyrid] Launching desktop toolbar [debug console enabled; log file: logs\lyrid_ui.log]...
"%PY%" -m lyrid.ui %*
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [Lyrid] Exited with error code %EXIT_CODE%. Check output above or logs\lyrid_ui.log
    pause
)
exit /b %EXIT_CODE%
