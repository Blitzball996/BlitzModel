@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
set "PYTHONUTF8=1"
set "OMP_NUM_THREADS=2"
set "MKL_NUM_THREADS=2"
pushd "%~dp0.." || exit /b 1
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Set up the Python environment first. See showcase\README.md
    popd
    pause
    exit /b 1
)
set "SESSION=runs\local-chat\last-request.json"
set "MEMORY=runs\local-chat\feedback.sqlite"
if not defined BLITZ_SERVER goto basic
if not defined BLITZ_LANGUAGE goto basic
if not exist "%BLITZ_SERVER%" goto basic
if not exist "%BLITZ_LANGUAGE%" goto basic
"%PY%" -m blitzmodel.dialogue --server "%BLITZ_SERVER%" --weights "%BLITZ_LANGUAGE%" --memory "%MEMORY%" --session "%SESSION%"
goto done
:basic
echo Optional language model disabled. Planning requires its own trained assets.
"%PY%" -m blitzmodel.dialogue --memory "%MEMORY%" --session "%SESSION%"
:done
set "result=%errorlevel%"
popd
if not "%result%"=="0" pause
exit /b %result%
