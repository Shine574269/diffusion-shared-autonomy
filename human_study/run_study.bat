@echo off
cd /d "%~dp0dp_robust"
set /p PID=Participant ID (e.g. P01): 
python teleop_pusht_sa.py --participant %PID%
pause
