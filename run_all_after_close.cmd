@echo off
chcp 65001 >nul
setlocal
set "PYTHONUTF8=1"
set "WATCH=%~dp0research-v2\daily\after_close.py"
set "K2RUN=%~dp0systematic_k2\run_k2_daily.py"
set "OPSMON=%~dp0research-v2\daily\ops_monitor.py"
set "PY=C:\Users\003905\AppData\Local\Programs\Python\Python312\python.exe"
set "D60=%~dp0src\d60_hour_check.py"
set "RC1=SKIP"
set "RC60=SKIP"
set "RC2=SKIP"
set "RCK2=SKIP"
set "RCOPS=SKIP"
set "HH=%time:~0,2%"
set "HH=%HH: =0%"
set /a HH=1%HH%-100
set "INTRADAY=0"
if %HH% LSS 15 set "INTRADAY=1"
set "PULLBACK_INTRADAY=%INTRADAY%"
if not exist "%WATCH%" (
  echo [ERROR] v2 after_close.py not found: %WATCH%
  if /i not "%~1"=="--silent" pause
  exit /b 1
)

if not defined KDATA_CMD (
  for %%F in ("%~dp0..\..\kdata*.cmd") do if not defined KDATA_CMD set "KDATA_CMD=%%~fF"
)
if not defined KDATA_CMD (
  echo [ERROR] kdata updater .cmd not found under the data root.
  echo         Expected: two levels up from this folder, filename kdata*.cmd
  if /i not "%~1"=="--silent" pause
  exit /b 1
)
if not exist "%KDATA_CMD%" (
  echo [ERROR] kdata updater not found: %KDATA_CMD%
  if /i not "%~1"=="--silent" pause
  exit /b 1
)

echo ============================================================
echo   AFTER-CLOSE CHAIN   1/5 kdata   2/5 60min   3/5 口径一+三本账   4/5 口径二   5/5 漂移与缺失体检
echo   Now: %date% %time%
echo   Intraday ^(before 15:00^): target = last completed trading day;
echo     60min check skipped ^(today's partial hour bars are ignored^).
echo   After 15:00: target = latest completed close once kdata is updated.
echo   Updater: %KDATA_CMD%
echo ============================================================
echo.
echo === 1/5  kdata day/week/hour update ^(--adjust none^) ===
pushd "%~dp0"
call :kdata_with_retry
set "RC1=%errorlevel%"
popd
echo.
if not "%RC1%"=="0" (
  echo [STOP] kdata updater returned %RC1% after %ATTEMPTS% attempt^(s^). Report NOT generated.
  echo         See the most recent source probes in "%~dp0..\..\logs\kdata.log".
  goto :ops_check
)

echo === 2/5  60min data check ^(d60: verify + targeted fix^) ===
if "%INTRADAY%"=="1" (
  echo 盘中模式：跳过 60min 体检（本次目标为上一交易日，小时线含今日盘中数据）
  goto :watch
)
if not exist "%PY%" (
  echo [WARN] Python312 not found, skip 60min check
  goto :watch
)
if not exist "%D60%" (
  echo [WARN] d60_hour_check.py not found, skip 60min check
  goto :watch
)
"%PY%" "%D60%" --fix --max-fix 200 --workers 12
set "RC60=%errorlevel%"
if "%RC60%"=="0" (
  echo 60min data OK
) else (
  echo [WARN] 60min check rc=%RC60%; see 00_fix\hour_check.json.
  echo         V2 does NOT depend on 60min bars, so the chain continues.
)
echo.
:watch
echo === 3/5  口径一: local day bars + qfq + 三形态/站稳扫描 + HTML + 前瞻三本账 ===
"%PY%" -X utf8 -B "%WATCH%"
set "RC2=%errorlevel%"
if not "%RC2%"=="0" (
  echo [ERROR] 口径一未产出完整报告 ^(rc=%RC2%^), 跳过口径二并触发缺失体检。
  goto :ops_check
)

echo.
echo === 4/5  口径二: 全定量双引擎明日执行单 + 纸面净值结算 ===
if not exist "%K2RUN%" (
  echo [WARN] systematic_k2\run_k2_daily.py not found, skip 口径二
  goto :ops_check
)
"%PY%" -X utf8 -B "%K2RUN%" --capital 300000 --etf-share 0.5
set "RCK2=%errorlevel%"
if not "%RCK2%"=="0" echo [WARN] 口径二运行异常 ^(rc=%RCK2%^), 不影响口径一报告。

:ops_check
echo.
echo === 5/5  运维体检: 复权因子漂移快照 + 双口径报告缺失告警 ===
if not exist "%OPSMON%" (
  echo [WARN] ops_monitor.py not found, skip ops check
  goto :summary
)
"%PY%" -X utf8 -B "%OPSMON%"
set "RCOPS=%errorlevel%"

:summary
echo.
echo === finished ^(kdata=%RC1%, 60min=%RC60%, v2=%RC2%, k2=%RCK2%, ops=%RCOPS%^) ===
set "FINAL_RC=%RC2%"
if not "%RC1%"=="0" set "FINAL_RC=%RC1%"
if not "%FINAL_RC%"=="0" echo [ERROR] 流水线未全绿，请查看 logs\ALERT_MISSING_REPORT_*.txt 与运行日志。
if /i not "%~1"=="--silent" pause
exit /b %FINAL_RC%

:kdata_with_retry
set "ATTEMPTS=0"
:kdata_attempt
set /a ATTEMPTS+=1
call "%KDATA_CMD%" --silent
set "RC1=%errorlevel%"
if "%RC1%"=="0" exit /b 0
if %ATTEMPTS% GEQ 3 exit /b %RC1%
echo [WARN] kdata attempt %ATTEMPTS%/3 returned %RC1%; retrying...
echo        Only symbols still behind will be fetched; no report is generated yet.
timeout /t 5 /nobreak >nul
goto :kdata_attempt
