@echo off
REM Activate the chatterbox conda env explicitly and run the agent.
REM This avoids the base-env-aiohttp-DNS bug seen in the previous run.

call conda activate chatterbox
if errorlevel 1 (
  echo [ERROR] Could not activate chatterbox env. Run: conda activate chatterbox
  exit /b 1
)

cd /d D:\bulbulv3voiceagent
echo [INFO] Python:  %CONDA_PREFIX%\python.exe
echo [INFO] Working:  %CD%
echo.

%CONDA_PREFIX%\python.exe agent.py console