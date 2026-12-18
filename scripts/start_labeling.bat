@echo off
title KOLENI Labeling Suite (MONAI 8000 + SAM2 8001 + 3D Slicer)
echo ======================================================================
echo    KOLENI Labeling Suite Launcher
echo    MONAI Label (8000) + SAM2.1-Small (8001) + 3D Slicer
echo ======================================================================
echo.

set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
for %%I in ("%SCRIPT_DIR%\..") do set "REPO_DIR=%%~fI"
set "MODULE_DIR=%REPO_DIR%\slicer_module"
set "SERVER_DIR=%REPO_DIR%\server"

if "%KOLENI_VENV_PYTHON%"=="" set "KOLENI_VENV_PYTHON=C:\Users\gleb1\monai\venv\Scripts\python.exe"
if "%KOLENI_MONAI_DIR%"=="" set "KOLENI_MONAI_DIR=C:\Users\gleb1\monai"
if "%KOLENI_MONAI_APP%"=="" set "KOLENI_MONAI_APP=C:\Users\gleb1\monai\apps\radiology"
if "%KOLENI_DB_DIR%"=="" set "KOLENI_DB_DIR=C:\Users\gleb1\db"
if "%KOLENI_SLICER_EXE%"=="" set "KOLENI_SLICER_EXE=C:\Users\gleb1\AppData\Local\slicer.org\3D Slicer 5.12.4\Slicer.exe"

if not exist "%KOLENI_VENV_PYTHON%" (
    echo [ERROR] Python venv not found: %KOLENI_VENV_PYTHON%
    pause
    exit /b 1
)

echo [1/4] Cleaning up old servers on ports 8000 and 8001...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8000 " ^| findstr "LISTENING"') do (
    taskkill /F /PID %%a >nul 2>&1
)
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8001 " ^| findstr "LISTENING"') do (
    taskkill /F /PID %%a >nul 2>&1
)
timeout /t 1 /nobreak >nul

set MONAI_LABEL_TRACKING_ENABLED=false
set CUDA_VISIBLE_DEVICES=0

echo [2/4] Starting MONAI Label Server (port 8000) and SAM2.1-Small Server (port 8001)...
start "MONAI Label Server (8000)" /min /D "%KOLENI_MONAI_DIR%" "%KOLENI_VENV_PYTHON%" "%SERVER_DIR%\monai_launch_wrapper.py" start_server --app "%KOLENI_MONAI_APP%" --studies "%KOLENI_DB_DIR%" --conf models deepedit
start "KOLENI SAM2 GPU Server (8001)" /min "%KOLENI_VENV_PYTHON%" "%SERVER_DIR%\sam2_server.py" --host 127.0.0.1 --port 8001

echo [3/4] Waiting for both servers to come online...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$mOk=$false; $sOk=$false; for($i=0;$i -lt 45;$i++){ if(-not $mOk){ try{ $r=Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8000/info/' -TimeoutSec 2; if($r.StatusCode -eq 200){ $mOk=$true; Write-Host '      [OK] MONAI Label (8000) is online.' } }catch{} }; if(-not $sOk){ try{ $r=Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8001/health' -TimeoutSec 2; if($r.StatusCode -eq 200){ $sOk=$true; Write-Host '      [OK] SAM2.1-Small GPU (8001) is online.' } }catch{} }; if($mOk -and $sOk){ break }; Start-Sleep -Seconds 1 }; if(-not $mOk){ Write-Host '      [WARN] MONAI Label (8000) still starting...' }; if(-not $sOk){ Write-Host '      [WARN] SAM2.1-Small (8001) still starting...' }"

if exist "%KOLENI_SLICER_EXE%" (
    echo [4/4] Launching 3D Slicer directly into KOLENI SAM2 3D Propagator...
    start "" "%KOLENI_SLICER_EXE%" --additional-module-paths "%MODULE_DIR%" --python-code "qt.QTimer.singleShot(1500, lambda: slicer.util.selectModule('KoleniSAM2'))"
) else (
    echo [ERROR] Slicer.exe not found at: %KOLENI_SLICER_EXE%
)

echo.
echo ======================================================================
echo  READY! Both servers are running minimized in taskbar.
echo  When you finish labeling, close 3D Slicer and press any key here
echo  to stop both servers and free GPU memory.
echo ======================================================================
pause

echo Stopping servers on ports 8000 and 8001...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8000 " ^| findstr "LISTENING"') do (
    taskkill /F /PID %%a >nul 2>&1
)
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8001 " ^| findstr "LISTENING"') do (
    taskkill /F /PID %%a >nul 2>&1
)
echo Done.
timeout /t 2 /nobreak >nul
