@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist "runtime\python.exe" (
  echo Extract the entire ZIP before starting PyBot-TTS.
  pause
  popd
  exit /b 1
)
"runtime\python.exe" -I -B -X utf8 "PyBot-TTS\portable\desktop.py" %*
set "status=%errorlevel%"
if not "%status%"=="0" if "%~1"=="" pause
popd
exit /b %status%
