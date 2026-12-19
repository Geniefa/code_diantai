@echo off
setlocal
pushd "%~dp0" || exit /b 1
echo Checking archived schedules and rebuilding tables. No solver will be started.
python -B reproduce.py
set "result=%errorlevel%"
if "%result%"=="0" (
  echo Done. Open the reproduced folder next to this file.
) else (
  echo Verification failed. See the message above and README.md for setup instructions.
)
popd
pause
exit /b %result%
