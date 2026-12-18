@echo off
setlocal
cd /d "%~dp0"
"C:\Users\003905\AppData\Local\Programs\Python\Python312\python.exe" -B -X utf8 observe.py --live
set "rc=%errorlevel%"
if not "%rc%"=="0" echo Research scan failed. Verify the official daily watch first.
if /i not "%~1"=="--silent" pause
exit /b %rc%
