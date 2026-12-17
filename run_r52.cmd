@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "PYTHONHASHSEED=2026"
set "PYTHONUTF8=1"
set "PYTHONPATH="
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
if not defined PYBOT_PYTHON if exist "D:\Anaconda\python.exe" set "PYBOT_PYTHON=D:\Anaconda\python.exe"
if not defined PYBOT_PYTHON set "PYBOT_PYTHON=python"
"%PYBOT_PYTHON%" -B -m tools.naturalness.cyber_r52.desk
set "result=%errorlevel%"
popd
if not "%result%"=="0" pause
exit /b %result%
