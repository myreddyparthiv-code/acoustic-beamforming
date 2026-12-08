@echo off
REM Runs ai\train.py with a Python that has PyTorch. Double-click for the default network,
REM or from a terminal:   train.cmd --name wide --width 512 --depth 4
REM
REM Which Python? In this order:
REM   1) ai\.venv            (made by setup_env.cmd)
REM   2) the path written in ai\python_path.txt   (one line; for a PyTorch you already have)
REM   3) plain "python"
cd /d "%~dp0"
set "PY=python"
if exist ".venv\Scripts\python.exe" (
    set "PY=.venv\Scripts\python.exe"
) else if exist "python_path.txt" (
    set /p PY=<python_path.txt
)
"%PY%" -c "import torch" 2>nul
if errorlevel 1 (
    echo PyTorch was not found with: %PY%
    echo Run setup_env.cmd once, or put the full path of a python.exe that has torch into python_path.txt
    pause
    exit /b 1
)
"%PY%" train.py %*
REM Keep the window open when started by double-click (then there are no arguments).
if "%~1"=="" pause
