@echo off
chcp 65001 >nul
setlocal
set "PYTHONUTF8=1"
set "PY=C:\Users\003905\AppData\Local\Programs\Python\Python312\python.exe"
set "SCRIPT=%~dp0systematic_k2\run_k2_daily.py"

if not exist "%PY%" (
  echo [ERROR] Python 3.12 not found: %PY%
  if /i not "%~1"=="--silent" pause
  exit /b 1
)

echo ============================================================
echo   口径二 (全定量双引擎) 每日执行单 + 前瞻纸面净值结算
echo   注: 需先完成 run_all_after_close.cmd 以刷新当日行情与扫描
echo ============================================================
"%PY%" -X utf8 -B "%SCRIPT%" %*
set "RC=%errorlevel%"
if not "%RC%"=="0" (
  echo [ERROR] k2_daily failed with code %RC%
)
if /i not "%~1"=="--silent" pause
exit /b %RC%
