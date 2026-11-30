@echo off
rem DL baselinelari (GPU). CPU v3 kosusu (E8 gecikme olcumu dahil) bitene kadar bekler, sonra baslar.
cd /d "%~dp0.."
echo WAIT %DATE% %TIME% > logs\dl_status.log
:bekle
findstr /B /C:"EXIT" logs\cpu_v3_status.log >nul 2>&1
if errorlevel 1 (
  timeout /t 30 /nobreak >nul
  goto bekle
)
echo START %DATE% %TIME% >> logs\dl_status.log
python -I -X utf8 kod\09_dl.py > logs\09_dl_stdout.log 2>&1
echo 09_EXIT=%ERRORLEVEL% >> logs\dl_status.log
echo EXIT %DATE% %TIME% >> logs\dl_status.log
