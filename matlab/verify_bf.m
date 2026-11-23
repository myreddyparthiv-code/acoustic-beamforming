%% VERIFY_BF  Basic delay-and-sum demo on a simulated 4-mic array.
% Scene: target = 1 kHz tone at +30 deg, interferer = 600 Hz tone at -40 deg,
% plus independent noise on every mic. We steer the array at the target and
% check (1) SNR before/after, (2) that each source is found at its true angle.
%
% Run: open this file in MATLAB and press Run (or type  verify_bf  in the
% Command Window while in the matlab/ folder).

here = fileparts(mfilename('fullpath'));      % folder this script lives in
addpath(fullfile(here, 'functions'));         % so MATLAB finds our helper functions
figdir = fullfile(here, '..', 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end

%% Array and scene
fs = 16000;   c = 343;                % sample rate (Hz), speed of sound (m/s)
M  = 4;       d = 0.04;               % 4 mics, 4 cm apart (< lambda/2 at 4 kHz)
mic_x = (0:M-1) * d;                  % mic positions along the x-axis (m)

t = (0:1/fs:3-1/fs)';                 % 3 seconds, as a column (the ' transposes)
target     = sin(2*pi*1000*t);
interferer = sin(2*pi*600*t);

rng(0);                               % fixed random seed -> same noise every run
mics = simulate_array(target, 30, mic_x, fs, c) ...
     + simulate_array(interferer, -40, mic_x, fs, c) ...
     + 0.3*randn(numel(t), M);        % "..." continues a line in MATLAB

%% 1) SNR before and after beamforming
steered = delay_and_sum(mics, fs, mic_x, 30, c);
fprintf('Single mic SNR : %6.2f dB\n', snr_db(target, mics(:,1)));
fprintf('Beamformed SNR : %6.2f dB\n', snr_db(target, steered));

% Gain against uncorrelated noise alone should be 10*log10(M) = 6.02 dB for 4 mics
noise = 0.3*randn(numel(t), M);
gain  = 10*log10(mean(noise(:,1).^2) / mean(delay_and_sum(noise, fs, mic_x, 30, c).^2));
fprintf('Noise-only gain: %6.2f dB (theory %.2f dB)\n', gain, 10*log10(M));

%% 2) Direction of arrival: sweep the beam and measure each source's band
% Total output power mixes both sources, so we measure each tone's band on its own.
angles = -90:1:90;
e1k  = zeros(size(angles));   e600 = zeros(size(angles));
for i = 1:numel(angles)
    y       = delay_and_sum(mics, fs, mic_x, angles(i), c);
    e1k(i)  = band_energy(y, fs, 1000);
    e600(i) = band_energy(y, fs, 600);
end
[~, i1] = max(e1k);   [~, i2] = max(e600);
fprintf('DOA of 1 kHz target    : %+d deg (true +30)\n', angles(i1));
fprintf('DOA of 600 Hz interferer: %+d deg (true -40)\n', angles(i2));

%% Plot
fig = figure('Position', [100 100 800 420]);  theme(fig, 'light');   % light theme so exported text is readable
plot(angles, 10*log10(e1k/max(e1k)), 'LineWidth', 1.5); hold on
plot(angles, 10*log10(e600/max(e600)), 'LineWidth', 1.5);
xline(30, '--', 'target');  xline(-40, '--', 'interferer');
grid on; xlabel('Steering angle (deg)'); ylabel('Band energy (dB re. max)');
title('Delay-and-sum beam scan, 4 mics, d = 4 cm');
legend('1 kHz target band', '600 Hz interferer band', 'Location', 'south');
exportgraphics(fig, fullfile(figdir, 'verify_bf.png'));
fprintf('Saved figures/verify_bf.png\n');
