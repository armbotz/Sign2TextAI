@echo off
setlocal

:: Simple wrapper for the PowerShell bundling script.
:: This ensures stability and avoids syntax errors in Batch.

set "PS1_FILE=%~dp0bundle_apps_for_ai.ps1"

if not exist "%PS1_FILE%" (
    echo [!] Could not find %PS1_FILE%
    exit /b 1
)

echo Starting Git Bundle Process...
powershell -NoProfile -ExecutionPolicy Bypass -File "%PS1_FILE%"

if %ERRORLEVEL% equ 0 (
    echo.
    echo Successfully bundled apps!
) else (
    echo.
    echo [!] An error occurred during bundling.
)

pause
