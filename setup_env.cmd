@echo off
REM Double-click to create the Python environment for this project.
REM Makes a private ".venv" folder so these packages don't clash with other projects.
cd /d "%~dp0"
python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Done. To use it later:  .venv\Scripts\activate   then   python final_bf.py
pause
