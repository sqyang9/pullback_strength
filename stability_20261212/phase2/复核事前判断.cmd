@echo off
setlocal
cd /d "%~dp0"
"C:\Users\003905\AppData\Local\Programs\Python\Python312\python.exe" -B -X utf8 journal.py
set "rc=%errorlevel%"
if not "%rc%"=="0" echo Check input journals and verified daily bars.
if /i not "%~1"=="--silent" pause
exit /b %rc%
