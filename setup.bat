@echo off
REM setup.bat — Run this once after cloning the repo (Windows only).
REM It creates a virtual environment, installs all packages, and registers the Jupyter kernel.
REM
REM HOW TO RUN (Windows):
REM   1. Open Command Prompt or PowerShell
REM   2. Navigate to the project folder:  cd %USERPROFILE%\Desktop\ml-group3-brain-tumor
REM   3. Run this script:                 setup.bat

echo.
echo ======================================================
echo   Brain Tumor ML -- Environment Setup
echo ======================================================
echo.

REM ── Step 1: Check Python ────────────────────────────────────────────────────
echo Checking Python...
python --version >nul 2>&1
if errorlevel 1 (
    echo.
    echo ERROR: Python is not installed or not on your PATH.
    echo Download it from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during installation.
    pause
    exit /b 1
)
python --version
echo   Version OK

REM ── Step 2: Create virtual environment ──────────────────────────────────────
echo.
echo Creating virtual environment (.venv)...
if exist .venv (
    echo   .venv already exists -- skipping creation
) else (
    python -m venv .venv
    echo   Created .venv
)

REM ── Step 3: Upgrade pip ──────────────────────────────────────────────────────
echo.
echo Upgrading pip...
.venv\Scripts\pip install --upgrade pip --quiet

REM ── Step 4: Install packages ─────────────────────────────────────────────────
echo.
echo Installing packages from requirements.txt...
echo   (PyTorch is large -- this may take 5-10 minutes on first run)
echo.
.venv\Scripts\pip install -r requirements.txt

REM ── Step 5: Register Jupyter kernel ─────────────────────────────────────────
echo.
echo Registering Jupyter kernel for VS Code...
.venv\Scripts\python -m ipykernel install --user --name=ml-brain-tumor --display-name "Brain Tumor ML (.venv)"

REM ── Done ─────────────────────────────────────────────────────────────────────
echo.
echo ======================================================
echo   Setup complete!
echo ======================================================
echo.
echo Next steps:
echo   1. Open VS Code
echo   2. Open your notebook in the notebooks/ folder
echo   3. Click 'Select Kernel' (top right) and choose:
echo      'Brain Tumor ML (.venv)'
echo   4. Run the pre-flight check cell at the top of your notebook
echo.
pause
