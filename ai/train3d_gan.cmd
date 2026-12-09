@echo off
rem Trains the conditional-GAN version of prior_res (same U-Net, plus a patch critic it learns to fool),
rem then scores it next to the others. Switch Laya to CPU first (laya_gpu_off.cmd). Keep the laptop awake.
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe

%PY% train3d.py --name prior_res_gan --inputs ct mask ff ps --residual --res 96 --gan --adv-weight 0.01 || goto :failed
%PY% eval3d.py --res 96 --runs prior_res ct_mask prior_res_gan || goto :failed

echo.
echo Done. Field scores: runs3d\comparison.csv   Training curve: runs3d\prior_res_gan\log.csv
pause
exit /b 0

:failed
echo.
echo A step FAILED (see the message above). Nothing after it was run.
pause
exit /b 1
