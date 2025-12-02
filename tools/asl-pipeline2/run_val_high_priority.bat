@echo off
title ASL Pipeline (Val) - High Priority
cd /d "%~dp0"

echo Activating virtual environment...
call .venv\Scripts\activate

echo.
echo ========================================================
echo Starting ASL Pipeline (Validation Set) with HIGH Priority
echo ========================================================
echo.

:: Launch Python with High Priority
:: /high = High Priority Class
:: /wait = Wait for completion before continuing script
start "ASL Pipeline Worker" /high /wait python src/asl_pipeline2/main.py --config configs/how2sign_val.yaml

echo.
echo Pipeline finished.
pause
