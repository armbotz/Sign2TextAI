@echo off
echo ==================================================
echo Universal ML v4 - Environment Setup
echo ==================================================

:: Check if .venv exists and jump to creation or activation
if exist ".venv" goto :ACTIVATE
echo [INFO] Creating virtual environment (.venv)...
python -m venv .venv
goto :ACTIVATE

:ACTIVATE
echo [INFO] .venv already exists or was just created.
echo [INFO] Activating .venv...
call .venv\Scripts\activate.bat

echo [INFO] Upgrade pip...
python -m pip install --upgrade pip

echo [INFO] Installing PyTorch (CUDA 11.8)...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

echo [INFO] Installing Project Dependencies (Editable Mode)...
pip install -e .[dev]

echo.
echo ==================================================
echo Setup Complete!
echo To work on the project, always run: .venv\Scripts\activate
echo ==================================================
pause
