@echo off
rem Compile check for adlx-telemetry on Windows. This is what the Windows box (or a CI runner with
rem the ADLX SDK) runs; Linux CI cannot build it because ADLX is a Windows API.
rem
rem Requires ADLX_SDK to point at the extracted ADLX SDK root (contains SDK\Include\ADLX.h).
rem Exit code 0 means the helper compiled.
setlocal
if "%ADLX_SDK%"=="" (
  echo error: set ADLX_SDK to the extracted ADLX SDK root ^(contains SDK\Include\ADLX.h^)
  exit /b 1
)
set "OUT=%TEMP%\adlx-telemetry-check"
if exist "%OUT%" rmdir /s /q "%OUT%"
cmake -S "%~dp0." -B "%OUT%" -G "Visual Studio 17 2022" -A x64 -DADLX_SDK="%ADLX_SDK%"
if errorlevel 1 exit /b 1
cmake --build "%OUT%" --config Release
if errorlevel 1 exit /b 1
echo compile check passed: %OUT%\Release\adlx-telemetry.exe
