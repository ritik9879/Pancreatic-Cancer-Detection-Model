@echo off
setlocal

cd /d "%~dp0"

echo ============================================================
echo   Pancreatic Cancer Survival Prediction - Run Pipeline
echo ============================================================

set "PY_CMD="
python --version >nul 2>nul && set "PY_CMD=python"
if not defined PY_CMD (
    py -3 --version >nul 2>nul && set "PY_CMD=py -3"
)
if not defined PY_CMD (
    echo [ERROR] Python was not found. Please install Python 3.10+ and add it to PATH.
    if not defined NOPAUSE pause
    exit /b 1
)

%PY_CMD% -c "import pandas, numpy, sklearn, matplotlib, joblib" >nul 2>nul
if errorlevel 1 (
    echo [INFO] Installing dependencies from requirements.txt...
    %PY_CMD% -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies.
        if not defined NOPAUSE pause
        exit /b 1
    )
)

set "DATA_FILE=data\sample_pancreatic_dataset.csv"
set "COUNTRY_ARG="

if not "%~1"=="" (
    set "DATA_FILE=%~1"
    if not "%~2"=="" set "COUNTRY_ARG=--country %~2"
) else if exist "data\Pancreatic_Cancer_Dataset.csv" (
    set "DATA_FILE=data\Pancreatic_Cancer_Dataset.csv"
    set "COUNTRY_ARG=--country India"
)

echo [INFO] Using dataset: %DATA_FILE%
if defined COUNTRY_ARG echo [INFO] Filter: %COUNTRY_ARG%
echo [INFO] Running training and evaluation...
echo.

%PY_CMD% src\train_model.py --data "%DATA_FILE%" %COUNTRY_ARG% --outdir results
if errorlevel 1 (
    echo.
    echo [ERROR] Pipeline execution failed.
    if not defined NOPAUSE pause
    exit /b 1
)

echo.
echo ============================================================
echo   Completed successfully. Outputs saved in:
echo   - results\metrics.json
echo   - results\rf_classification_report.txt
echo   - results\lr_classification_report.txt
echo   - results\figures\
echo   - results\models\
echo ============================================================

if not defined NOPAUSE pause
endlocal
