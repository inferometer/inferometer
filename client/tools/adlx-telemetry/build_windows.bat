@echo off
rem Build adlx-telemetry.exe with MSVC (Visual Studio 2022, x64).
rem
rem   1. Download the ADLX SDK (v2.0, see README.md) and extract it.
rem   2. set ADLX_SDK=C:\path\to\ADLX
rem   3. build_windows.bat
rem
rem The result is build\Release\adlx-telemetry.exe. Copy it next to inferometer.exe or put it on PATH.
setlocal
if "%ADLX_SDK%"=="" (
  echo error: set ADLX_SDK to the extracted ADLX SDK root ^(contains SDK\Include\ADLX.h^)
  exit /b 1
)
cmake -S "%~dp0." -B "%~dp0build" -G "Visual Studio 17 2022" -A x64 -DADLX_SDK="%ADLX_SDK%"
if errorlevel 1 exit /b 1
cmake --build "%~dp0build" --config Release
if errorlevel 1 exit /b 1
echo built %~dp0build\Release\adlx-telemetry.exe
