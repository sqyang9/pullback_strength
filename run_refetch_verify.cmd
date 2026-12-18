@echo off
chcp 65001 >nul
setlocal
REM ===========================================================================
REM  ONE-SHOT after-close full refetch + full-chain verification.
REM  Double click to run. This is a DIAGNOSTIC entry, not the daily entry.
REM
REM  It does NOT change any signal rule. d02 (eastmoney fqt=2 real-hfq refetch)
REM  is SKIPPED BY DEFAULT: on 2026-11-10 it returned 8 ok / 892 fail in 900
REM  symbols, so running it wastes ~40 min and blocks the Word. Pass
REM  --with-hfq-refetch to opt in; even then a kdata source probe reporting
REM  eastmoney unavailable auto-skips it (warn only, chain continues).
REM  The chain always takes:
REM     - a d58 snapshot (code / conclusions / latest Word) BEFORE anything,
REM     - a FULL backup of 01_data\stock_hfq into B\backups\<ts>_HFQ_before,
REM       because WORK_RULES.md section 6 explicitly excludes 01_data from d58.
REM  A gate stops the chain if the snapshot or the backup fails.
REM
REM  Order (11 steps, each logged, verdict + report at the end):
REM    0 env + cost table   1 snapshot before   2 HFQ backup   3 baseline before
REM    4 kdata update       5 d02 real hfq (SKIP by default)  6 60min check/fix
REM    7 d59 align/verify-adj  8 d57 Word (--no-copy)        9 sec-3 acceptance
REM   10 baseline after + compare   11 REPORT.md + snapshot after + audit
REM
REM  Word is generated with --no-copy by default: the hand-edited Word in the
REM  Claw workspace root is NEVER overwritten. Pass --copy to allow syncing.
REM
REM  Usage (double click = full verify, expect 5-10 min, keep this window open):
REM      run_refetch_verify.cmd
REM  Useful switches (passed through to d61_refetch_verify.py):
REM      run_refetch_verify.cmd --dry-run              check only, writes nothing
REM      run_refetch_verify.cmd --selftest            read-only baseline check
REM      run_refetch_verify.cmd --with-hfq-refetch  opt in to d02 real-hfq refetch
REM      run_refetch_verify.cmd --skip-hfq-refetch  legacy no-op (d02 already skipped)
REM      run_refetch_verify.cmd --no-open             do not auto-open the report
REM      run_refetch_verify.cmd --copy                allow Word sync to Claw
REM      run_refetch_verify.cmd --workers 12
REM  Advanced: set KDATA_CMD to point at another updater (for tests).
REM  Report: A\00_fix\ (newest refetch-verify folder) \REPORT.md
REM ===========================================================================

set "PY=C:\Users\003905\AppData\Local\Programs\Python\Python312\python.exe"
set "ORCH=%~dp0src\d61_refetch_verify.py"

if not exist "%PY%" (
  echo [ERROR] Python312 not found: %PY%
  pause
  exit /b 1
)
if not exist "%ORCH%" (
  echo [ERROR] orchestrator not found: %ORCH%
  pause
  exit /b 1
)

echo ============================================================
echo   CLOSE REFETCH + FULL-CHAIN VERIFY  (one-shot diagnostic)
echo   Now: %date% %time%
echo   A: %~dp0
echo   d02 real-hfq refetch is SKIPPED by default (opt in: --with-hfq-refetch).
echo   Daily entry is still run_all_after_close.cmd - do not confuse them.
echo   Expected duration: 5-10 min (d02 opt-in: 10-40 min). Do NOT close.
echo ============================================================
echo.

"%PY%" "%ORCH%" %*
set "RC=%errorlevel%"

echo.
echo ============================================================
if "%RC%"=="0" (
  echo   RESULT: ALL GREEN. See the report opened above.
) else (
  if "%RC%"=="2" (
    echo   RESULT: FAIL found. Read the "problem list" in the report.
  ) else (
    echo   RESULT: exit code %RC%. See the report and logs for details.
  )
)
echo   Report dir: %~dp000_fix  (latest refetch-verify folder)
echo ============================================================
echo.
pause
exit /b %RC%
