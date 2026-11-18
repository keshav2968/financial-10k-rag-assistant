@echo off
REM One-click reproduction on Windows: setup -> data -> 6 indexes -> benchmark -> README numbers -> tests.
REM Full output goes to logs\run_all.log. Takes roughly 30-90 minutes on a laptop CPU.
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist logs mkdir logs
set LOG=logs\run_all.log
echo ==== run_all started %date% %time% ==== > %LOG%

python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if %errorlevel%==0 (set "PY=python") else (set "PY=py -3")
echo Using Python: %PY%
%PY% --version >> %LOG% 2>&1 || goto :error

if not exist .venv (
  echo [1/7] Creating virtual environment...
  %PY% -m venv .venv >> %LOG% 2>&1 || goto :error
)
call .venv\Scripts\activate.bat || goto :error

echo [2/7] Installing requirements (first run takes a few minutes)...
python -m pip install --upgrade pip >> %LOG% 2>&1
pip install -r requirements.txt >> %LOG% 2>&1 || goto :error

echo [3/7] Downloading FinanceBench questions + 64 10-K PDFs (~140 MB)...
python -m scripts.download_data >> %LOG% 2>&1 || goto :error

echo [4/7] Building 6 FAISS indexes (3 chunkers x 2 embedding models) - the long step...
python -m scripts.build_index --all >> %LOG% 2>&1 || goto :error

echo [5/7] Running the retrieval benchmark...
python -m scripts.benchmark >> %LOG% 2>&1 || goto :error

echo [6/7] Writing measured numbers into README.md...
python -m scripts.update_readme >> %LOG% 2>&1 || goto :error

echo [7/7] Running tests...
python -m pytest -q >> %LOG% 2>&1 || goto :error

echo ==== run_all finished OK %date% %time% ==== >> %LOG%
echo.
echo DONE. Results are in the results\ folder. Start the app with:  .venv\Scripts\streamlit run app.py
pause
exit /b 0

:error
echo ==== run_all FAILED %date% %time% ==== >> %LOG%
echo.
echo FAILED - see logs\run_all.log for details.
pause
exit /b 1
