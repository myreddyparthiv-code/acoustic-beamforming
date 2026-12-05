@echo off
rem Opens 3D Slicer and shows the MATLAB results stored in slicer\data.
rem Double-click this file. (%~dp0 means "the folder this .cmd file is in".)
setlocal

rem Look for Slicer.exe in the two places the installer uses. The last match wins,
rem which is the newest version when several are installed.
set "SLICER_EXE="
for /d %%D in ("%LOCALAPPDATA%\slicer.org\*Slicer*") do if exist "%%D\Slicer.exe" set "SLICER_EXE=%%D\Slicer.exe"
if not defined SLICER_EXE for /d %%D in ("%ProgramFiles%\slicer.org\*Slicer*") do if exist "%%D\Slicer.exe" set "SLICER_EXE=%%D\Slicer.exe"
if not defined SLICER_EXE goto no_slicer
if not exist "%~dp0data\scene.json" goto no_data

start "" "%SLICER_EXE%" --python-script "%~dp0fus_scene.py"
exit /b 0

:no_slicer
echo Could not find 3D Slicer. Install it from https://download.slicer.org
echo or edit this file and set SLICER_EXE to the full path of Slicer.exe.
pause
exit /b 1

:no_data
echo slicer\data\scene.json is missing.
echo Run matlab\focused_ultrasound_3d.m in MATLAB first; it writes the files 3D Slicer shows.
pause
exit /b 1
