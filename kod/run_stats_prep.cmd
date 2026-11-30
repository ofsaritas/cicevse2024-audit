@echo off
rem Istatistik hazirligi: E4/E5 tahmin kaydiyla yeniden kosu + _old duyarlilik analizi (CPU, Scheduled Task).
cd /d "%~dp0.."
echo START %DATE% %TIME% > logs\stats_prep_status.log
python -I -X utf8 kod\05_e4_e5.py > logs\05_e4_e5_rerun_stdout.log 2>&1
echo 05_EXIT=%ERRORLEVEL% >> logs\stats_prep_status.log
python -I -X utf8 kod\10_sensitivity_old.py > logs\10_sensitivity_old_stdout.log 2>&1
echo 10_EXIT=%ERRORLEVEL% >> logs\stats_prep_status.log
echo EXIT %DATE% %TIME% >> logs\stats_prep_status.log
