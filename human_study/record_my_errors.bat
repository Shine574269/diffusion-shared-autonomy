@echo off
rem Record your own unassisted teleoperation (20 trials) and measure your error structure against the copilot
cd /d "%~dp0dp_robust"
python teleop_pusht_sa.py --participant self01 --conditions none --perturb n --trials 20 --practice 2 --no-questionnaire --fixed-order
python analyze_human_error.py --steps study_data\self01\steps.csv --out study_data\self01\error_structure.csv
pause
