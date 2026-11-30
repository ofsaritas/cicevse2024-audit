@echo off
rem E8 maliyet olcumu yeniden kosusu: DL (GPU) kosusu bitene kadar bekler, makine sakinken olcer.
cd /d "%~dp0.."
echo WAIT %DATE% %TIME% > logs\cost_status.log
:bekle
findstr /B /C:"EXIT" logs\dl_status.log >nul 2>&1
if errorlevel 1 (
  timeout /t 30 /nobreak >nul
  goto bekle
)
timeout /t 60 /nobreak >nul
echo START %DATE% %TIME% >> logs\cost_status.log
python -I -X utf8 kod\08_cost.py > logs\08_cost_stdout.log 2>&1
echo 08_EXIT=%ERRORLEVEL% >> logs\cost_status.log
echo EXIT %DATE% %TIME% >> logs\cost_status.log
