@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\activate.bat" (
  call ".venv\Scripts\activate.bat"
)
python FQB_millionaire_show.py --port 18090
pause
