@echo off
REM One-command start for Windows (macOS/Linux: bash start.sh). No dataset needed.
REM
REM   start.bat             set up (first run only) and open the dashboard
REM   start.bat test        run the test suite
REM   start.bat synthetic   run the whole pipeline on generated data (a few minutes)
REM   start.bat data        download one month of the real REES46 data (~1.7 GB download)
REM   start.bat store       open the live store website + API at http://localhost:8000
REM
REM The first run creates .venv and installs requirements.txt (about 5-10 minutes, ~2 GB).
REM Needs Python 3.10-3.13 from python.org (3.12 recommended; the "py" launcher is used).
setlocal
cd /d "%~dp0"

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  set "BASE="
  for %%v in (3.12 3.11 3.13 3.10) do (
    if not defined BASE (
      py -%%v -c "import sys" >nul 2>&1 && set "BASE=py -%%v"
    )
  )
  if not defined BASE (
    echo Python 3.10-3.13 not found. Install Python 3.12 from https://www.python.org and run again.
    exit /b 1
  )
  echo Creating .venv ...
  call %%BASE%% -m venv .venv || exit /b 1
)

if not exist ".venv\.installed" (
  echo Installing packages ^(first run only, a few minutes^)...
  "%PY%" -m pip install --upgrade pip -q
  "%PY%" -m pip install -r requirements.txt || exit /b 1
  echo done> ".venv\.installed"
)

set "CMD=%~1"
if "%CMD%"=="" set "CMD=dashboard"

if /i "%CMD%"=="dashboard" (
  echo Opening the dashboard at http://localhost:8501  ^(Ctrl+C to stop^)
  "%PY%" -m streamlit run app\main.py
) else if /i "%CMD%"=="test" (
  "%PY%" -m pytest -q
) else if /i "%CMD%"=="synthetic" (
  for %%d in (data\synthetic_try\interim data\synthetic_try\processed results\synthetic_try\tables results\synthetic_try\runs results\synthetic_try\figures) do if not exist %%d mkdir %%d
  "%PY%" scripts\01_prepare_data.py --mode synthetic --set paths.interim_dir=data/synthetic_try/interim --set paths.processed_dir=data/synthetic_try/processed --set paths.tables_dir=results/synthetic_try/tables --set paths.runs_dir=results/synthetic_try/runs --set paths.figures_dir=results/synthetic_try/figures --set paths.all_runs_csv=results/synthetic_try/tables/all_runs.csv || exit /b 1
  "%PY%" scripts\02_build_features.py --mode synthetic --set paths.interim_dir=data/synthetic_try/interim --set paths.processed_dir=data/synthetic_try/processed --set paths.tables_dir=results/synthetic_try/tables --set paths.runs_dir=results/synthetic_try/runs --set paths.figures_dir=results/synthetic_try/figures --set paths.all_runs_csv=results/synthetic_try/tables/all_runs.csv || exit /b 1
  "%PY%" scripts\03_run_experiments.py --mode synthetic --set paths.interim_dir=data/synthetic_try/interim --set paths.processed_dir=data/synthetic_try/processed --set paths.tables_dir=results/synthetic_try/tables --set paths.runs_dir=results/synthetic_try/runs --set paths.figures_dir=results/synthetic_try/figures --set paths.all_runs_csv=results/synthetic_try/tables/all_runs.csv || exit /b 1
  echo Done. Result tables: results\synthetic_try\tables\ ^(synthetic data, so the numbers are not meaningful^).
) else if /i "%CMD%"=="data" (
  "%PY%" scripts\00_download_data.py --mode dev
) else if /i "%CMD%"=="store" (
  echo Opening the live store at http://localhost:8000  ^(live operations: /live, API docs: /docs; Ctrl+C to stop^)
  "%PY%" -m uvicorn src.api.app:app --port 8000
) else (
  echo Usage: start.bat [dashboard^|test^|synthetic^|data^|store]
  exit /b 2
)
endlocal
