@echo off
setlocal
cd /d "%~dp0"
if exist "%~dp0..\..\work\toolcheck\ucrt64\bin\g++.exe" set "PATH=%~dp0..\..\work\toolcheck\ucrt64\bin;%PATH%"
where g++ >nul 2>&1 || (echo Add a C++17 compiler with OpenMP to PATH. & pause & exit /b 1)
python run.py --quick
set "result=%ERRORLEVEL%"
if not "%result%"=="0" echo Demo failed. See the diagnostic above.
if not defined SPMV_NO_PAUSE pause
exit /b %result%
