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
set "WORLD=showcase\model\world.pt"
if not defined BLITZ_VISION set "BLITZ_VISION=runs\scene\Qwen3-VL-2B-Instruct-Q8_0.gguf"
if not defined BLITZ_MMPROJ set "BLITZ_MMPROJ=runs\scene\mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf"
if not defined BLITZ_SERVER goto basic
if not exist "%BLITZ_SERVER%" goto basic
if not exist "%BLITZ_VISION%" goto basic
if not exist "%BLITZ_MMPROJ%" goto basic
"%PY%" -m blitzmodel.lab --checkpoint "%WORLD%" --server "%BLITZ_SERVER%" --vision "%BLITZ_VISION%" --mmproj "%BLITZ_MMPROJ%"
goto done
:basic
echo Vision model not configured. Image measurements are available.
"%PY%" -m blitzmodel.lab --checkpoint "%WORLD%"
:done
set "result=%errorlevel%"
popd
if not "%result%"=="0" pause
exit /b %result%
