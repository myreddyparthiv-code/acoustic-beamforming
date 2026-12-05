@echo off
rem Starts the live demo: MATLAB computes, 3D Slicer draws. Double-click this file.
rem   1. MATLAB starts in its own black window and runs fus3d_slicer_link.
rem      Its start-up can take a minute or two. Leave that window open.
rem   2. 3D Slicer opens with the control panel on the right. It says
rem      "Waiting for MATLAB" until MATLAB is ready, then the field appears.
rem Closing 3D Slicer stops MATLAB as well.
setlocal

set "SLICER_EXE="
for /d %%D in ("%LOCALAPPDATA%\slicer.org\*Slicer*") do if exist "%%D\Slicer.exe" set "SLICER_EXE=%%D\Slicer.exe"
if not defined SLICER_EXE for /d %%D in ("%ProgramFiles%\slicer.org\*Slicer*") do if exist "%%D\Slicer.exe" set "SLICER_EXE=%%D\Slicer.exe"
if not defined SLICER_EXE goto no_slicer
if not exist "%~dp0data\scene.json" goto no_data

where matlab >nul 2>nul
if errorlevel 1 goto no_matlab
rem "start" opens a new window; "cmd /c" runs MATLAB inside it so its messages are visible there.
start "FUS live link - MATLAB (closes when 3D Slicer closes)" cmd /c matlab -batch "cd('%~dp0..\matlab'); fus3d_slicer_link"
goto open_slicer

:no_matlab
echo MATLAB is not on the PATH, so it was not started automatically.
echo Start MATLAB yourself, go to the matlab folder and run:  fus3d_slicer_link
echo 3D Slicer will open now and wait for it.
pause

:open_slicer
start "" "%SLICER_EXE%" --python-script "%~dp0fus_live.py"
exit /b 0

:no_slicer
echo Could not find 3D Slicer. Install it from https://download.slicer.org
echo or edit this file and set SLICER_EXE to the full path of Slicer.exe.
pause
exit /b 1

:no_data
echo slicer\data\scene.json is missing.
echo Run matlab\focused_ultrasound_3d.m in MATLAB first; it writes the head phantom 3D Slicer shows.
pause
exit /b 1
