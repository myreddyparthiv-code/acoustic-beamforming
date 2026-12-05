%% DSP_ZPLANE_ANALYSIS  The beamformer seen as a digital filter: pole-zero (z-plane) plots.
% Three analyses for the report, each tied to one Signals & Systems idea:
%   1) SPACE.  A uniform array IS an FIR filter. Its zeros on the unit circle
%      are the nulls of the beam pattern, and the part of the circle the array
%      can "see" explains grating lobes and why low frequencies are hard to reject.
%   2) TIME.   Digital band-pass filters for a 500 kHz ultrasound burst: poles,
%      zeros, frequency response, and why the filter's delay matters for beamforming.
%   3) DELAY.  A firing delay of D clock ticks is the system z^-D. Rounding the
%      delays to the clock costs focal pressure, following a sinc rule.
% Saves figures/dsp_zplane_array.png, dsp_zplane_filters.png, dsp_delay_quantization.png
%
% Needs the Signal Processing Toolbox (butter, fir1, freqz, grpdelay, filtfilt, chebwin, hilbert).
% Run: open this file in MATLAB and press Run.

here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, 'functions'));
figdir = fullfile(here, '..', 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end
blue = [0.12 0.35 0.55];   orange = [0.80 0.33 0.10];   green = [0.20 0.55 0.25];   grey = [0.45 0.45 0.45];

%% 1) SPACE: the array polynomial
% M elements spaced d apart, steered to theta0, give the response
%     AF(theta) = sum_m  w(m) * z^m     with   z = exp(j*psi),
%     psi = 2*pi*(d/lambda)*(sin(theta) - sin(theta0))
% psi is the phase step between neighbouring elements: a "spatial frequency",
% playing the role that omega plays for a filter in time. So the weights w are
% the taps of an FIR filter, and the beam pattern is that filter's frequency
% response read along the unit circle. Only the arc of psi reached by real
% angles (-90..90 deg) is "visible"; it is 2*d/lambda turns long.
fig = figure('Position', [40 40 1560 720]);  theme(fig, 'light');
tl  = tiledlayout(fig, 2, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
d_mic = 0.04;  c_air = 343;                           % the 4-mic array of verify_bf.m
cases = { ...
    ones(1,8),       0.5,                          0,  {blue},         {'d = \lambda/2'},     'A  8 elements, d = \lambda/2'
    ones(1,8),       2.0,                          0,  {blue},         {'d = 2\lambda'},      'B  Spacing 2\lambda: grating lobes'
    chebwin(8,30).', 0.5,                          0,  {blue},         {'Chebyshev, 30 dB'},  'C  Chebyshev weights (apodization)'
    ones(1,4),       d_mic*[1000 600]/c_air,       30, {blue, orange}, {'1 kHz', '600 Hz'},   'D  4 mics, 4 cm apart, steered to 30\circ'};
for c = 1:4
    [w, d_lam, steer, colors, labels, name] = cases{c, :};
    ax_z = nexttile(tl, c);        % top row: z-plane
    ax_b = nexttile(tl, c + 4);    % bottom row: beam pattern
    array_panel(ax_z, ax_b, w, d_lam, steer, colors, labels);
    title(ax_z, name);  ax_z.TitleHorizontalAlignment = 'left';
end
% Mark the interferer of verify_bf.m (600 Hz from -40 deg) on panel D's beam pattern
psi_i = 2*pi*d_mic*600/c_air * (sind(-40) - sind(30));
rej   = 20*log10(abs(polyval(ones(1,4)/4, exp(1j*psi_i))));
plot(ax_b, -40, rej, 'v', 'Color', orange, 'MarkerFaceColor', orange, 'HandleVisibility', 'off');
text(ax_b, -38, rej - 4, sprintf('interferer: %.1f dB', rej), 'FontSize', 8, 'Color', orange);
exportgraphics(fig, fullfile(figdir, 'dsp_zplane_array.png'), 'Resolution', 200);
fprintf('1) Array polynomial\n');
fprintf('   8 elements, uniform: zeros at angles %s deg (the 8th roots of 1, except z = 1)\n', ...
        mat2str(sort(round(rad2deg(angle(roots(ones(1,8))))))'));
fprintf('   visible arc = 2*d/lambda turns: %.1f turn at lambda/2, %.1f turns at 2*lambda\n', 2*0.5, 2*2.0);
fprintf('   4-mic array: arc is %.2f turns at 1 kHz and %.2f at 600 Hz, so no zero is reachable;\n', ...
        2*d_mic*1000/c_air, 2*d_mic*600/c_air);
fprintf('   the 600 Hz interferer at -40 deg is only reduced by %.1f dB\n', -rej);
fprintf('   Saved figures/dsp_zplane_array.png\n');

%% 2) TIME: band-pass filters for the 500 kHz burst
fs = 5e6;   f0 = 500e3;                               % 10 samples per ultrasound cycle
band = [400e3 600e3];                                 % pass band (Hz)
% butter/fir1 take frequencies as a fraction of the Nyquist frequency fs/2.
[b_iir, a_iir] = butter(2, band/(fs/2), 'bandpass');  % IIR: 4 poles (order 2 doubles for a band-pass)
b_fir = fir1(60, band/(fs/2), 'bandpass');            % FIR: 61 taps, symmetric -> linear phase
p_iir = roots(a_iir);
fprintf('2) Filters at fs = %.0f MHz\n', fs/1e6);
fprintf('   IIR poles: radius %s, angle %s deg  ->  resonance near angle*fs/360 = %s kHz\n', ...
        mat2str(round(abs(p_iir(imag(p_iir) > 0))', 3)), mat2str(round(rad2deg(angle(p_iir(imag(p_iir) > 0)))', 1)), ...
        mat2str(round(rad2deg(angle(p_iir(imag(p_iir) > 0)))'*fs/360/1e3)));
fprintf('   all poles inside the unit circle (max radius %.3f) -> stable\n', max(abs(p_iir)));

% Test signal: a 20-cycle burst buried in noise and a strong 50 kHz hum
rng(2);
n     = (0:1999)';   t = n/fs;                        % 400 microseconds
n0    = 500;   len = round(20*fs/f0);                 % burst starts at sample 500 (100 us), lasts 20 cycles
clean = zeros(size(t));
clean(n0 + (1:len)) = hann(len) .* sin(2*pi*f0*(0:len-1)'/fs);
x = clean + 0.4*randn(size(t)) + 1.5*sin(2*pi*50e3*t);

y_iir  = filter(b_iir, a_iir, x);                     % ordinary (causal) IIR filtering
y_fir  = filter(b_fir, 1, x);                         % ordinary FIR filtering
y_zero = filtfilt(b_iir, a_iir, x);                   % forward then backward: the delays cancel
% Filtering is linear, so the burst and the noise can be followed through each
% filter separately: c_* is what the filter does to the burst alone.
c_iir  = filter(b_iir, a_iir, clean);
c_fir  = filter(b_fir, 1, clean);
c_zero = filtfilt(b_iir, a_iir, clean);
lags   = [find_delay(c_iir, clean), find_delay(c_fir, clean), find_delay(c_zero, clean)];
% SNR inside the 40 us window that holds the burst: burst power there / noise power.
win    = n0 + (1:len);
snr_db = @(sig, noi, lag) 10*log10(mean(sig(win + lag).^2) / mean(noi.^2));
fprintf('   SNR in the burst window: raw %.1f dB; after IIR %.1f, FIR %.1f, zero-phase %.1f dB\n', ...
        snr_db(clean, x - clean, 0), snr_db(c_iir, y_iir - c_iir, lags(1)), ...
        snr_db(c_fir, y_fir - c_fir, lags(2)), snr_db(c_zero, y_zero - c_zero, lags(3)));
fprintf('   burst arrives late by: IIR %d samples, FIR %d samples (= (taps-1)/2), zero-phase %d samples\n', lags);
fprintf('   one sample = %.0f deg of phase at 500 kHz, so every channel must get the SAME filter delay\n', 360*f0/fs);

fig = figure('Position', [40 40 1560 720]);  theme(fig, 'light');
tl  = tiledlayout(fig, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
ax = nexttile(tl);  draw_zplane(ax, roots(b_iir), p_iir);
title(ax, 'A  IIR band-pass (Butterworth): poles near the circle');  ax.TitleHorizontalAlignment = 'left';
ax = nexttile(tl);  draw_zplane(ax, roots(b_fir), zeros(numel(b_fir)-1, 1));
title(ax, 'B  FIR band-pass (61 taps): zeros only');  ax.TitleHorizontalAlignment = 'left';

[H_iir, f] = freqz(b_iir, a_iir, 2048, fs);           % frequency response = H(z) on the unit circle
H_fir      = freqz(b_fir, 1,     2048, fs);
ax = nexttile(tl);  hold(ax, 'on');
xregion(ax, band(1)/1e3, band(2)/1e3, 'FaceColor', [0.6 0.6 0.6], 'FaceAlpha', 0.25, 'HandleVisibility', 'off');
plot(ax, f/1e3, 20*log10(abs(H_iir)), 'Color', orange, 'LineWidth', 1.4, 'DisplayName', 'IIR');
plot(ax, f/1e3, 20*log10(abs(H_fir)), 'Color', blue,   'LineWidth', 1.4, 'DisplayName', 'FIR');
ylim(ax, [-80 5]);  grid(ax, 'on');  xlabel(ax, 'Frequency (kHz)');  ylabel(ax, 'Gain (dB)');
legend(ax, 'Location', 'northeast');
title(ax, 'C  Frequency response');  ax.TitleHorizontalAlignment = 'left';

g_iir = grpdelay(b_iir, a_iir, 2048, fs);             % group delay = how late each frequency comes out
g_fir = grpdelay(b_fir, 1,     2048, fs);
ax = nexttile(tl);  hold(ax, 'on');
xregion(ax, band(1)/1e3, band(2)/1e3, 'FaceColor', [0.6 0.6 0.6], 'FaceAlpha', 0.25, 'HandleVisibility', 'off');
plot(ax, f/1e3, g_iir, 'Color', orange, 'LineWidth', 1.4, 'DisplayName', 'IIR: changes with frequency');
plot(ax, f/1e3, g_fir, 'Color', blue,   'LineWidth', 1.4, 'DisplayName', 'FIR: constant (linear phase)');
xlim(ax, [200 800]);  ylim(ax, [0 40]);  grid(ax, 'on');
xlabel(ax, 'Frequency (kHz)');  ylabel(ax, 'Group delay (samples)');  legend(ax, 'Location', 'northeast', 'FontSize', 7);
title(ax, 'D  Group delay');  ax.TitleHorizontalAlignment = 'left';

ax = nexttile(tl);  hold(ax, 'on');
plot(ax, t*1e6, x, 'Color', [0.7 0.7 0.7], 'DisplayName', 'received (noise + 50 kHz hum)');
plot(ax, t*1e6, clean, 'k', 'LineWidth', 1, 'DisplayName', 'true burst');
grid(ax, 'on');  xlabel(ax, 'Time (\mus)');  ylabel(ax, 'Amplitude');  legend(ax, 'Location', 'northeast', 'FontSize', 7);
title(ax, 'E  Burst buried in noise');  ax.TitleHorizontalAlignment = 'left';

ax = nexttile(tl);  hold(ax, 'on');
env = @(y) abs(hilbert(y));                           % envelope = size of the burst without the 500 kHz wiggle
plot(ax, t*1e6, env(clean),  'k',  'LineWidth', 1.2, 'DisplayName', 'true burst');
plot(ax, t*1e6, env(y_iir),  'Color', orange, 'LineWidth', 1.2, 'DisplayName', sprintf('IIR (late by %d samples)', lags(1)));
plot(ax, t*1e6, env(y_fir),  'Color', blue,   'LineWidth', 1.2, 'DisplayName', sprintf('FIR (late by %d samples)', lags(2)));
plot(ax, t*1e6, env(y_zero), 'Color', green,  'LineWidth', 1.2, 'DisplayName', 'zero-phase (filtfilt)');
xlim(ax, [80 180]);  grid(ax, 'on');  xlabel(ax, 'Time (\mus)');  ylabel(ax, 'Envelope');  legend(ax, 'Location', 'northeast', 'FontSize', 7);
title(ax, 'F  After filtering: same burst, different delays');  ax.TitleHorizontalAlignment = 'left';
exportgraphics(fig, fullfile(figdir, 'dsp_zplane_filters.png'), 'Resolution', 200);
fprintf('   Saved figures/dsp_zplane_filters.png\n');

%% 3) DELAY: firing delays rounded to the sample clock (uses the 3D model)
% Hardware fires each element after a whole number D of clock ticks: the system
% z^-D (D poles at z = 0, gain exactly 1, phase -omega*D). Rounding the ideal
% delay to the nearest tick leaves a phase error spread evenly over
% +/- 180*f0/fs degrees. Averaging exp(j*error) over that range gives
% sin(pi*f0/fs)/(pi*f0/fs), so the focal pressure follows a sinc rule.
S = fus3d_setup(dx=4e-3);                             % coarse grid: only single points are evaluated here
T = fus3d_pose(S.pose0(1), S.pose0(2), S.pose0(3));   target = S.target0;   % the demo's transducer position and target
[~, exact] = fus3d_simulate(S, T, target, true, volume=false);
p_exact    = abs(fus3d_field(S, target, exact.el, exact.w));
clocks = [1 1.5 2 2.5 3 4 5 6 8 10 15 20 40] * 1e6;   % sample clocks to try (Hz)
ratio  = zeros(size(clocks));
for i = 1:numel(clocks)
    [~, q]   = fus3d_simulate(S, T, target, true, volume=false, fs_clock=clocks(i));
    ratio(i) = abs(fus3d_field(S, target, q.el, q.w)) / p_exact;    % pressure at the target, rounded vs exact
end
xs = S.f0 ./ clocks;
theory = sin(pi*xs) ./ (pi*xs);
fprintf('3) Delay rounding (pressure at the target relative to exact delays)\n');
fprintf('   clock (MHz):  %s\n', sprintf('%6.1f', clocks/1e6));
fprintf('   simulated  :  %s\n', sprintf('%6.3f', ratio));
fprintf('   sinc rule  :  %s\n', sprintf('%6.3f', theory));

[~, q2] = fus3d_simulate(S, T, target, true, volume=false, fs_clock=2e6);   % a coarse 2 MHz clock, to show the steps
[d_sorted, order] = sort(exact.delays);
fig = figure('Position', [40 40 1400 400]);  theme(fig, 'light');
tl  = tiledlayout(fig, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
ax = nexttile(tl);  hold(ax, 'on');
plot(ax, 1:S.n_el, d_sorted*1e6, 'k', 'LineWidth', 1.2, 'DisplayName', 'exact delay');
stairs(ax, 1:S.n_el, q2.delays(order)*1e6, 'Color', orange, 'DisplayName', 'rounded to a 2 MHz clock');
grid(ax, 'on');  xlabel(ax, 'Element (sorted by delay)');  ylabel(ax, 'Firing delay (\mus)');
legend(ax, 'Location', 'northwest', 'FontSize', 7);
title(ax, 'A  A delay is z^{-D}: whole clock ticks only');  ax.TitleHorizontalAlignment = 'left';

ax = nexttile(tl);  hold(ax, 'on');
err2  = 360*S.f0*(q2.delays - exact.delays);          % phase error in degrees
[~, q10] = fus3d_simulate(S, T, target, true, volume=false, fs_clock=10e6);
err10 = 360*S.f0*(q10.delays - exact.delays);
histogram(ax, err2,  -50:5:50, 'FaceColor', orange, 'DisplayName', '2 MHz clock');
histogram(ax, err10, -50:5:50, 'FaceColor', blue,   'DisplayName', '10 MHz clock');
grid(ax, 'on');  xlabel(ax, 'Phase error per element (deg)');  ylabel(ax, 'Number of elements');
legend(ax, 'Location', 'northeast', 'FontSize', 7);
title(ax, 'B  Rounding error as phase');  ax.TitleHorizontalAlignment = 'left';

ax = nexttile(tl);  hold(ax, 'on');
ff = linspace(1.6, 80, 400);
plot(ax, ff, 100*sin(pi./ff)./(pi./ff), 'Color', grey, 'LineWidth', 1.4, 'DisplayName', 'sinc rule');
plot(ax, clocks/S.f0, 100*ratio, 'o', 'Color', blue, 'MarkerFaceColor', blue, 'DisplayName', '3D simulation');
set(ax, 'XScale', 'log');  xlim(ax, [1.6 100]);  ylim(ax, [50 102]);  grid(ax, 'on');
xlabel(ax, 'Clock ticks per ultrasound cycle, f_s / f_0');  ylabel(ax, 'Pressure at the target (% of exact)');
legend(ax, 'Location', 'southeast', 'FontSize', 7);
title(ax, 'C  Focal pressure vs clock rate');  ax.TitleHorizontalAlignment = 'left';
exportgraphics(fig, fullfile(figdir, 'dsp_delay_quantization.png'), 'Resolution', 200);
fprintf('   Saved figures/dsp_delay_quantization.png\n');

%% ---------------- helpers (local functions must come last in a script) ----------------
function draw_zplane(ax, z, p)
% Pole-zero plot: unit circle, zeros as o, poles as x (the same picture as MATLAB's zplane(b,a)).
ang = linspace(0, 2*pi, 400);
plot(ax, cos(ang), sin(ang), 'Color', [0.55 0.55 0.55]);  hold(ax, 'on');
plot(ax, [-1.7 1.7], [0 0], ':', 'Color', [0.7 0.7 0.7]);
plot(ax, [0 0], [-1.7 1.7], ':', 'Color', [0.7 0.7 0.7]);
plot(ax, real(z), imag(z), 'o', 'Color', [0.12 0.35 0.55], 'MarkerSize', 6, 'LineWidth', 1.2);
plot(ax, real(p), imag(p), 'x', 'Color', [0.80 0.33 0.10], 'MarkerSize', 9, 'LineWidth', 1.5);
if numel(p) > 1 && all(abs(p) < 1e-9)                 % many poles on top of each other at z = 0
    text(ax, 0.08, 0.12, sprintf('(%d)', numel(p)), 'FontSize', 8, 'Color', [0.80 0.33 0.10]);
end
axis(ax, 'equal');  axis(ax, [-1.7 1.7 -1.7 1.7]);  box(ax, 'on');
xlabel(ax, 'Re(z)');  ylabel(ax, 'Im(z)');
end

function array_panel(ax_z, ax_b, w, d_lam, steer, colors, labels)
% Top: zeros of the array polynomial and the visible arc. Bottom: the beam pattern they give.
w  = w / sum(w);                                      % main lobe = 0 dB
zr = roots(w);                                        % zeros of the polynomial with coefficients w
draw_zplane(ax_z, zr, zeros(numel(w)-1, 1));
plot(ax_z, 1, 0, 'p', 'Color', 'k', 'MarkerFaceColor', 'k', 'MarkerSize', 9);   % z = 1: the main lobe
th = linspace(-90, 90, 3601);
hold(ax_b, 'on');
for i = 1:numel(d_lam)
    psi = 2*pi*d_lam(i) * (sind(th) - sind(steer));   % phase step between neighbours for each angle
    % Visible arc, drawn just outside the circle. The radius grows slowly so
    % that an arc longer than one turn shows up as a spiral.
    rad = 1.12 + 0.10*(i-1) + 0.07*(psi - psi(1))/(2*pi);
    plot(ax_z, rad.*cos(psi), rad.*sin(psi), 'Color', colors{i}, 'LineWidth', 2.2);
    AF = abs(polyval(w, exp(1j*psi)));                % the polynomial evaluated ON the unit circle
    plot(ax_b, th, 20*log10(AF + 1e-6), 'Color', colors{i}, 'LineWidth', 1.4, 'DisplayName', labels{i});
    % Nulls: every zero on the unit circle that the visible arc passes over.
    for z0 = zr(abs(abs(zr) - 1) < 1e-6).'
        k = ceil((psi(1) - angle(z0))/(2*pi)) : floor((psi(end) - angle(z0))/(2*pi));   % which turns reach it
        s = sind(steer) + (angle(z0) + 2*pi*k) / (2*pi*d_lam(i));                        % sin(theta) of each null
        plot(ax_b, asind(max(min(s, 1), -1)), -48*ones(size(s)), 'o', 'Color', colors{i}, ...
             'MarkerSize', 4, 'HandleVisibility', 'off');
    end
end
text(ax_z, -1.6, -1.5, sprintf('visible arc (turns): %s', strjoin(compose('%.2g', 2*d_lam), ', ')), 'FontSize', 8);
ylim(ax_b, [-50 2]);  xlim(ax_b, [-90 90]);  grid(ax_b, 'on');  set(ax_b, 'XTick', -90:30:90);
xlabel(ax_b, 'Angle (deg)');  ylabel(ax_b, 'Response (dB)');
if numel(d_lam) > 1, legend(ax_b, 'Location', 'southeast', 'FontSize', 7); end   % only needed when two curves share a panel
end

function lag = find_delay(y, clean)
% How many samples the burst in y lags behind the clean burst: the shift that
% lines up their envelopes best (cross-correlation at shifts of -100..100 samples).
[r, lags] = xcorr(abs(hilbert(y)), abs(hilbert(clean)), 100);
[~, i]    = max(r);
lag       = lags(i);
end
