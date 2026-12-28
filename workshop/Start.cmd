@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
if exist "runtime\python.exe" (
  set "PYEXE=runtime\python.exe"
  set "APP=workshop\app.py"
) else (
  set "PYEXE=..\runtime\python.exe"
  set "APP=app.py"
)
if not exist "%PYEXE%" (
  echo Please extract the full Windows release ZIP, including runtime.
  if "%~1"=="" pause
  popd
  exit /b 1
)
"%PYEXE%" -I -B -X utf8 "%APP%" %*
set "status=%errorlevel%"
if not "%status%"=="0" if "%~1"=="" pause
popd
exit /b %status%
