@echo off
chcp 65001 >nul
setlocal
set "PYTHONUTF8=1"
set "PY=C:\Users\003905\AppData\Local\Programs\Python\Python312\python.exe"
set "SYNC=%~dp0src\d59_sync_hfq.py"
set "SCRIPT=%~dp0src\d57_daily_watch.py"

if not exist "%PY%" (
  echo Python not found: %PY%
  echo Please edit PY in this .cmd file.
  pause
  exit /b 1
)
if not exist "%SYNC%" (
  echo Sync script not found: %SYNC%
  pause
  exit /b 1
)
if not exist "%SCRIPT%" (
  echo Script not found: %SCRIPT%
  pause
  exit /b 1
)

echo === step 1/2  data layer sync ^(raw day line vs hfq^) ===
echo Checking real adjustment factors in 01_data\verified_hfq ...
"%PY%" "%SYNC%" --workers 8
if errorlevel 1 (
  echo.
  echo [ERROR] HFQ sync failed or was aborted. Word NOT generated.
  echo         Check the message above; inspect 00_fix\verified_hfq_status.json and retry.
  pause
  exit /b 1
)

echo.
echo === step 2/2  daily watchlist generator ===
echo Scanning candidates, rendering Word ...
"%PY%" "%SCRIPT%" %*
set "WATCH_RC=%errorlevel%"
echo.
echo === finished ===
pause
exit /b %WATCH_RC%
