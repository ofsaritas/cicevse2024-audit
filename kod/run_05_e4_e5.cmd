@echo off
rem E4/E5 tam kosu (Scheduled Task). Cikti UTF-8: Python logging dosyasi + stdout yonlendirmesi.
cd /d "%~dp0.."
python -I -X utf8 kod\05_e4_e5.py > logs\05_e4_e5_stdout.log 2>&1
echo EXIT_CODE=%ERRORLEVEL% >> logs\05_e4_e5_stdout.log
