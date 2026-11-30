@echo off
rem E1-E3 tam kosu (Scheduled Task tarafindan cagrilir). Cikti UTF-8: Python logging dosyasi + stdout yonlendirmesi.
set PYTHONIOENCODING=utf-8
cd /d "%~dp0.."
python -I kod\04_tree.py > logs\04_tree_stdout.log 2>&1
echo EXIT_CODE=%ERRORLEVEL% >> logs\04_tree_stdout.log
