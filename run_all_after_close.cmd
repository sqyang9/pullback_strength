@echo off
chcp 65001 >nul
setlocal
REM ===========================================================================
REM  After-close chain: (1) kdata day/week/hour -> (2) 60min check/fix
REM                     -> (3) HFQ sync + daily watch Word.
REM  This file only CALLS the existing entries. It never edits kdata's
REM  updater, never adds --adjust hfq, and never changes any signal rule.
REM  60min is checked by d60; a gap is WARNed, never blocks the Word
REM  ^(the current signal rule uses daily bars only^).
REM
REM  Usage (double click after market close):
REM      run_all_after_close.cmd
REM  Extra arguments are passed through to d57, e.g. --no-copy / --as-of / --top / --workers
REM      run_all_after_close.cmd --no-copy
REM  Advanced: set env var KDATA_CMD to point at another updater (used for tests).
REM ===========================================================================

set "PYTHONUTF8=1"
set "WATCH=%~dp0run_daily_watch.cmd"
set "PY=C:\Users\003905\AppData\Local\Programs\Python\Python312\python.exe"
set "D60=%~dp0src\d60_hour_check.py"
set "RC60=SKIP"
if not exist "%WATCH%" (
  echo [ERROR] run_daily_watch.cmd not found: %WATCH%
  pause
  exit /b 1
)

if not defined KDATA_CMD (
  for %%F in ("%~dp0..\..\kdata*.cmd") do if not defined KDATA_CMD set "KDATA_CMD=%%~fF"
)
if not defined KDATA_CMD (
  echo [ERROR] kdata updater .cmd not found under the data root.
  echo         Expected: two levels up from this folder, filename kdata*.cmd
  pause
  exit /b 1
)
if not exist "%KDATA_CMD%" (
  echo [ERROR] kdata updater not found: %KDATA_CMD%
  pause
  exit /b 1
)

echo ============================================================
echo   AFTER-CLOSE CHAIN   1/3 kdata   2/3 60min   3/3 daily watch
echo   Now: %date% %time%
echo   Recommended: run after 15:00 close. Running intraday will NOT
echo   write today's bar ^(trading calendar stops at the last close^).
echo   Updater: %KDATA_CMD%
echo ============================================================
echo.
echo === 1/3  kdata day/week/hour update ^(--adjust none^) ===
call "%KDATA_CMD%" --silent
set "RC1=%errorlevel%"
echo.
if not "%RC1%"=="0" (
  echo [STOP] kdata updater returned %RC1%. Word NOT generated.
  echo         See the most recent source probes in "%~dp0..\..\logs\kdata.log".
  echo         If all sources show WinError 10061, check network or proxy and retry.
  echo         The updater may display category error code 0 after a failure.
  echo         Only run run_daily_watch.cmd separately once daily bars are current.
  pause
  exit /b %RC1%
)

echo === 2/3  60min data check ^(d60: verify + targeted fix^) ===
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
  echo         Word does NOT depend on 60min bars, so the chain continues.
)
echo.
:watch
echo === 3/3  HFQ sync ^(d59^) + daily watch Word ^(d57^) ===
call "%WATCH%" %*
set "RC2=%errorlevel%"
echo.
echo === chain finished ^(kdata=%RC1%, 60min=%RC60%, watch=%RC2%^) ===
exit /b %RC2%
