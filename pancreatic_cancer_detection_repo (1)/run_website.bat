@echo off
setlocal

cd /d "%~dp0"

echo ============================================================
echo   Pancreatic Cancer Survival Prediction - Web App Launcher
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

%PY_CMD% -c "import flask, pandas, numpy, sklearn, matplotlib, joblib" >nul 2>nul
if errorlevel 1 (
    echo [INFO] Installing dependencies from requirements.txt...
    %PY_CMD% -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies.
        if not defined NOPAUSE pause
        exit /b 1
    )
)

if not exist "results\models\logistic_regression_pipeline.joblib" (
    echo [INFO] Models not found. Training pipeline first...
    if exist "data\Pancreatic_Cancer_Dataset.csv" (
        %PY_CMD% src\train_model.py --data data\Pancreatic_Cancer_Dataset.csv --country India --outdir results
    ) else (
        %PY_CMD% src\train_model.py --data data\sample_pancreatic_dataset.csv --outdir results
    )
    if errorlevel 1 (
        echo [ERROR] Model training failed.
        if not defined NOPAUSE pause
        exit /b 1
    )
)

set "PORT=5000"
if not "%~1"=="" set "PORT=%~1"

echo [INFO] Starting website at http://127.0.0.1:%PORT%
echo [INFO] Press Ctrl+C in this window to stop the server.
echo.

%PY_CMD% src\app.py --host 127.0.0.1 --port %PORT% --open
if errorlevel 1 (
    echo [ERROR] Web server exited with an error.
    if not defined NOPAUSE pause
    exit /b 1
)

endlocal
