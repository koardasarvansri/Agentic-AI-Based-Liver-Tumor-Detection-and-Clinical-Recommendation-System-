@echo off
setlocal
cd /d "%~dp0"
title Prepare 3Dircadb Dataset
echo ================================================
echo   Prepare 3Dircadb dataset (manual alternative)
echo ================================================
echo RUN.bat already does this automatically when it finds the folder.
echo.
if not exist "venv\Scripts\python.exe" (
  echo ERROR: Run RUN.bat once first so the packages are installed.
  pause
  exit /b 1
)
set /p SRC=Paste the FULL path of the extracted 3Dircadb folder (contains PATIENT_DICOM and MASKS_DICOM): 
if not exist "%SRC%" (
  echo ERROR: That folder does not exist.
  pause
  exit /b 1
)
echo.
echo   1 = tumour dataset only  (keeps your current liver dataset)   [recommended]
echo   2 = liver AND tumour datasets (REPLACES the liver train/val folders)
set /p CHOICE=Choose 1 or 2: 
set ONLY=tumour
if "%CHOICE%"=="2" set ONLY=both
call "venv\Scripts\activate.bat"
python prepare_ircad_dataset.py --src "%SRC%" --out . --only %ONLY% --overwrite
echo.
if errorlevel 1 (echo Dataset preparation failed. Read the error above.) else (echo Done. Start RUN.bat and open Models to train.)
pause
