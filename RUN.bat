@echo off
setlocal EnableExtensions
title LiverVision Studio - Setup

echo ================================================
echo          LiverVision Studio - Windows
echo ================================================
echo.

REM Use a temporary short drive path to avoid Windows MAX_PATH errors
REM caused by deeply nested PyTorch package files.
set "LV_DRIVE=Z:"
subst %LV_DRIVE% "%~dp0" >nul 2>&1
if not exist "%LV_DRIVE%\" (
    echo [INFO] Could not create short drive Z:. Continuing with normal folder path.
    cd /d "%~dp0"
) else (
    cd /d %LV_DRIVE%\
)

if not exist "venv\Scripts\python.exe" (
    echo [1/7] Creating Python virtual environment...
    py -3 -m venv venv
    if errorlevel 1 (
        python -m venv venv
        if errorlevel 1 (
            echo ERROR: Python 3 was not found. Install Python 3.10 or newer and try again.
            if exist "%LV_DRIVE%\" subst %LV_DRIVE% /d >nul 2>&1
            pause
            exit /b 1
        )
    )
)

call "venv\Scripts\activate.bat"
if errorlevel 1 (
    echo ERROR: Could not activate the virtual environment.
    if exist "%LV_DRIVE%\" subst %LV_DRIVE% /d >nul 2>&1
    pause
    exit /b 1
)

echo [2/7] Updating pip...
python -m pip install --upgrade pip
if errorlevel 1 (
    echo WARNING: pip update failed; continuing with installed pip.
)

echo.
echo [3/7] Installing CPU-only PyTorch to avoid CUDA long-path files...
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (
    echo.
    echo ERROR: CPU PyTorch installation failed.
    echo Check your internet connection and try RUN.bat again.
    if exist "%LV_DRIVE%\" subst %LV_DRIVE% /d >nul 2>&1
    pause
    exit /b 1
)

echo.
echo [4/7] Installing the remaining application packages...
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo ERROR: One or more application packages could not be installed.
    if exist "%LV_DRIVE%\" subst %LV_DRIVE% /d >nul 2>&1
    pause
    exit /b 1
)

echo.
echo [5/7] Looking for your own FCN-ResNet50 file (optional)...
python setup_assets.py
if errorlevel 1 (
    echo ERROR: Dataset/setup preparation failed. Read the message above.
    if exist "%LV_DRIVE%\" subst %LV_DRIVE% /d >nul 2>&1
    pause
    exit /b 1
)

echo.
echo [6/7] Checking the bundled dataset and tumour videos...
python build_demo_assets.py
if errorlevel 1 (
    echo WARNING: could not prepare the bundled dataset. The app still starts.
)

echo.
echo [7/7] Preparing all models (FCN-ResNet50, U-Net, Attention U-Net, UNet++, Swin UNETR).
echo       First run only: this can take 20-60 minutes on a CPU (estimate). Keep this window open.
python bootstrap_models.py
if errorlevel 1 (
    echo WARNING: model preparation did not finish. The app will continue it in the background.
)

echo.
echo Starting LiverVision Studio...
echo Keep this window open while using the application.
start "" http://127.0.0.1:5000/studio
python app.py

echo.
echo LiverVision Studio has stopped.
if exist "%LV_DRIVE%\" subst %LV_DRIVE% /d >nul 2>&1
pause
