@echo off
rem Opens 3D Slicer with the trained 3D networks' predictions next to k-Wave.
rem Double-click this file. First time: run  ai\.venv\Scripts\python.exe ai\demo3d_export.py
setlocal
set "SLICER_EXE="
for /d %%D in ("%LOCALAPPDATA%\slicer.org\*Slicer*") do if exist "%%D\Slicer.exe" set "SLICER_EXE=%%D\Slicer.exe"
if not defined SLICER_EXE for /d %%D in ("%ProgramFiles%\slicer.org\*Slicer*") do if exist "%%D\Slicer.exe" set "SLICER_EXE=%%D\Slicer.exe"
if not defined SLICER_EXE goto no_slicer
if not exist "%~dp0data\nn3d\info.json" goto no_data
start "" "%SLICER_EXE%" --python-script "%~dp0nn3d_demo.py"
exit /b 0

:no_slicer
echo Could not find 3D Slicer. Install it from https://download.slicer.org
pause
exit /b 1

:no_data
echo slicer\data\nn3d is missing. Run this first, from the repository folder:
echo    ai\.venv\Scripts\python.exe ai\demo3d_export.py
pause
exit /b 1
