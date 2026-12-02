@echo off
rem Extract the two model files from the Kaggle dataset zip in E:\essay\kaggle
cd /d "%~dp0dp_robust\models"
tar -xf "%~dp0..\kaggle\dp-shared-autonomy.zip" copilot_cnn.pt operator_transformer.pt
dir
pause
