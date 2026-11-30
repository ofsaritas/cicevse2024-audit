@echo off
rem PLAN v3 CPU deneyleri (Scheduled Task): D1-D5, E6-E7, ardindan E8 (maliyet olcumu en sonda, makine sakinken).
cd /d "%~dp0.."
echo START %DATE% %TIME% > logs\cpu_v3_status.log
python -I -X utf8 kod\06_audit_d.py > logs\06_audit_d_stdout.log 2>&1
echo 06_EXIT=%ERRORLEVEL% >> logs\cpu_v3_status.log
python -I -X utf8 kod\07_e6_e7.py > logs\07_e6_e7_stdout.log 2>&1
echo 07_EXIT=%ERRORLEVEL% >> logs\cpu_v3_status.log
python -I -X utf8 kod\08_cost.py > logs\08_cost_stdout.log 2>&1
echo 08_EXIT=%ERRORLEVEL% >> logs\cpu_v3_status.log
echo EXIT %DATE% %TIME% >> logs\cpu_v3_status.log
