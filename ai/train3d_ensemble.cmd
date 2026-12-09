@echo off
rem Trains 4 more copies of prior_res (seeds 2 to 5; prior_res itself is seed 1), then scores the
rem 5-network ensemble and runs the GO / RE-AIM decision box. About 5.5 hours on the RTX 3050 laptop.
rem Switch Laya to CPU first (laya_gpu_off.cmd): 96^3 needs about 3.1 GB of GPU memory. Keep the laptop awake.
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe

for %%S in (2 3 4 5) do (
    %PY% train3d.py --name prior_res_s%%S --inputs ct mask ff ps --residual --res 96 --seed %%S || goto :failed
)
%PY% eval3d.py --res 96 --runs prior_res ct_mask --ensemble prior_res prior_res_s2 prior_res_s3 prior_res_s4 prior_res_s5 || goto :failed
%PY% decide3d.py || goto :failed

echo.
echo Done. Field scores: runs3d\comparison.csv   Decisions: runs3d\decisions.csv
pause
exit /b 0

:failed
echo.
echo A step FAILED (see the message above). Nothing after it was run.
pause
exit /b 1
