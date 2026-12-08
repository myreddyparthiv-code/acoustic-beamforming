@echo off
rem Trains the two 3D networks at 96^3 one after the other, then scores them.
rem About 3 hours on the RTX 3050 laptop. Switch Laya off first: 96^3 needs about 3.1 GB of GPU memory.
rem Double-click to run, or run from a terminal in this folder. Keep the laptop from sleeping.
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe

rem 1) CT + our linear model as input, learning only the correction to the linear model
%PY% train3d.py --name prior_res --inputs ct mask ff ps --residual --res 96 || goto :failed
rem 2) CT only, the comparison without our physics
%PY% train3d.py --name ct_mask --inputs ct mask --res 96 || goto :failed
rem 3) Score both against k-Wave next to our linear model and the pretrained DeepTFUS
%PY% eval3d.py --res 96 --runs prior_res ct_mask || goto :failed

echo.
echo Done. Results table: runs3d\comparison.csv   Training curves: runs3d\^<name^>\log.csv
pause
exit /b 0

:failed
echo.
echo A step FAILED (see the message above). Nothing after it was run.
pause
exit /b 1
