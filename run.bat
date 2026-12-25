@echo off
setlocal
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    where python >nul 2>nul
    if errorlevel 1 (
        echo [ERROR] Python was not found in PATH. Please install Python 3.10+ and try again.
        pause
        exit /b 1
    )

    echo Creating virtual environment...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )

    call "venv\Scripts\activate.bat"
    echo Installing dependencies...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies.
        pause
        exit /b 1
    )
) else (
    call "venv\Scripts\activate.bat"
)

python hand.py
pause
