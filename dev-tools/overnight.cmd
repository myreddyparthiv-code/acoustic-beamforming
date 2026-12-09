@echo off
rem Overnight run 2026-12-09: GAN version, then ensemble seeds 2-5, then scoring. No pauses (runs unattended).
rem Each training step runs even if the one before failed; the log says which ones failed.
cd /d C:\Users\DELL\beamforming-check\ai
set PY=.venv\Scripts\python.exe
set LOG=C:\Users\DELL\beamforming-check\dev-tools\overnight_log.txt
echo START %date% %time% > %LOG%

%PY% -u train3d.py --name prior_res_gan --inputs ct mask ff ps --residual --res 96 --gan --adv-weight 0.01 >> %LOG% 2>&1
echo STEP gan exit %errorlevel% %time% >> %LOG%
for %%S in (2 3 4 5) do (
    %PY% -u train3d.py --name prior_res_s%%S --inputs ct mask ff ps --residual --res 96 --seed %%S >> %LOG% 2>&1
    echo STEP seed %%S exit !errorlevel! %time% >> %LOG%
)
%PY% -u eval3d.py --res 96 --runs prior_res ct_mask prior_res_gan --ensemble prior_res prior_res_s2 prior_res_s3 prior_res_s4 prior_res_s5 >> %LOG% 2>&1
echo STEP eval exit %errorlevel% %time% >> %LOG%
%PY% -u decide3d.py >> %LOG% 2>&1
echo STEP decide exit %errorlevel% %time% >> %LOG%
echo DONE %date% %time% >> %LOG%
