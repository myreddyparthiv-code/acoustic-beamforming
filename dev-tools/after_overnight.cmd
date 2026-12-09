@echo off
rem Runs after overnight.cmd: transformer from scratch, JEPA pretraining + transformer fine-tune,
rem the GAN again with a corrected adversarial weight (0.0001), then benchmark, decision box,
rem copy the score tables and logs to ai\results3d\ and commit + push them. Unattended, no pauses.
setlocal enabledelayedexpansion
set ROOT=C:\Users\DELL\beamforming-check
set LOG=%ROOT%\dev-tools\after_overnight_log.txt
echo WAITING for overnight.cmd %date% %time% > %LOG%
:wait
findstr /b "DONE" %ROOT%\dev-tools\overnight_log.txt >nul 2>&1 || (timeout /t 300 /nobreak >nul & goto :wait)
echo START %date% %time% >> %LOG%
cd /d %ROOT%\ai
set PY=.venv\Scripts\python.exe

%PY% -u train3d.py --name tx_scratch --inputs ct mask ff ps --residual --res 96 --arch tx --lr 5e-4 >> %LOG% 2>&1
echo STEP tx_scratch exit !errorlevel! %time% >> %LOG%
%PY% -u jepa3d.py --name jepa --res 96 >> %LOG% 2>&1
echo STEP jepa exit !errorlevel! %time% >> %LOG%
%PY% -u train3d.py --name tx_jepa --inputs ct mask ff ps --residual --res 96 --arch tx --lr 5e-4 --init runs3d\jepa\encoder.pt >> %LOG% 2>&1
echo STEP tx_jepa exit !errorlevel! %time% >> %LOG%
%PY% -u train3d.py --name prior_res_gan --inputs ct mask ff ps --residual --res 96 --gan --adv-weight 0.0001 >> %LOG% 2>&1
echo STEP gan exit !errorlevel! %time% >> %LOG%
%PY% -u eval3d.py --res 96 --runs prior_res ct_mask prior_res_gan tx_scratch tx_jepa --ensemble prior_res prior_res_s2 prior_res_s3 prior_res_s4 prior_res_s5 >> %LOG% 2>&1
echo STEP eval exit !errorlevel! %time% >> %LOG%
%PY% -u bench3d.py >> %LOG% 2>&1
echo STEP bench exit !errorlevel! %time% >> %LOG%
%PY% -u decide3d.py >> %LOG% 2>&1
echo STEP decide exit !errorlevel! %time% >> %LOG%

rem ---- save the results (score tables, training curves, configs, logs; never weights) and push
if not exist results3d mkdir results3d
copy /y runs3d\*.csv results3d\ >nul
for %%R in (prior_res prior_res_s2 prior_res_s3 prior_res_s4 prior_res_s5 ct_mask prior_res_gan tx_scratch jepa tx_jepa) do (
    if exist runs3d\%%R\log.csv copy /y runs3d\%%R\log.csv results3d\%%R_log.csv >nul
    if exist runs3d\%%R\config.json copy /y runs3d\%%R\config.json results3d\%%R_config.json >nul
)
copy /y %ROOT%\dev-tools\overnight_log.txt results3d\ >nul
copy /y %LOG% results3d\ >nul
cd /d %ROOT%
git add ai\results3d >> %LOG% 2>&1
git commit -q -m "Overnight 3D results: ensemble, cGAN, transformer vs JEPA, benchmark" -m "Score tables, training curves, configs and logs only (weights stay local: dataset licence)." -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" >> %LOG% 2>&1
git push -q origin main >> %LOG% 2>&1
echo STEP push exit !errorlevel! %time% >> %LOG%
echo DONE %date% %time% >> %LOG%
