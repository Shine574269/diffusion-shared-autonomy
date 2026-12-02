@echo off
rem Quick check: 1 practice trial and 1 trial per condition, no perturbation, no questionnaire
cd /d "%~dp0dp_robust"
python teleop_pusht_sa.py --participant test00 --practice 1 --trials 1 --perturb n --no-questionnaire
pause
