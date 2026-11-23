%% BEAM_ANALYSIS  The three standard experiments for the report.
%  (a) Theoretical beam pattern: why 600 Hz is hard to reject with a small array
%  (b) SNR gain vs number of mics: measured vs the 10*log10(M) rule
%  (c) Mic spacing: grating lobes (false beams) appear when d > lambda/2

here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, 'functions'));
figdir = fullfile(here, '..', 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end

fs = 16000;  c = 343;  steer = 30;
th = -90:0.5:90;
fig = figure('Position', [100 100 1200 380]);  theme(fig, 'light');

%% (a) Array response at one frequency, no audio needed
% Response = |average over mics of exp(j*k*x*(sin(theta) - sin(steer)))|
subplot(1,3,1); hold on
for M = [4 8 16]
    x = (0:M-1) * 0.04;
    for f = [600 1000]
        k = 2*pi*f/c;
        r = abs(mean(exp(1j*k*(sind(th(:)) - sind(steer)) * x), 2));  % (angles x mics) -> mean over mics
        plot(th, 20*log10(r + eps), 'DisplayName', sprintf('%d mics, %d Hz', M, f));
    end
end
ylim([-30 0]); grid on; xlabel('Angle (deg)'); ylabel('Response (dB)');
title('(a) Beam pattern, steered to 30^\circ'); legend('Location', 'southwest', 'FontSize', 7);

%% (b) Measured noise reduction vs number of mics
Ms = [2 4 8 16];  gain = zeros(size(Ms));
rng(1);
for i = 1:numel(Ms)
    x = (0:Ms(i)-1) * 0.04;
    noise = randn(fs*2, Ms(i));          % 2 s of independent noise per mic
    y = delay_and_sum(noise, fs, x, steer, c);
    gain(i) = 10*log10(mean(noise(:,1).^2) / mean(y.^2));
end
subplot(1,3,2);
plot(Ms, gain, 'o-', 'LineWidth', 1.5); hold on
plot(Ms, 10*log10(Ms), 'k--');
set(gca, 'XScale', 'log', 'XTick', Ms); grid on
xlabel('Number of mics'); ylabel('Noise reduction (dB)');
title('(b) SNR gain vs mic count'); legend('measured', '10 log_{10}(M)', 'Location', 'northwest');
fprintf('Noise gain (dB) for M = %s : %s\n', mat2str(Ms), mat2str(round(gain, 2)));

%% (c) Spacing at 4 kHz: lambda/2 = 4.3 cm
subplot(1,3,3); hold on
f = 4000;  k = 2*pi*f/c;
for d = [0.02 0.04 0.08 0.12]
    x = (0:7) * d;
    r = abs(mean(exp(1j*k*(sind(th(:)) - sind(steer)) * x), 2));
    plot(th, 20*log10(r + eps), 'DisplayName', sprintf('d = %d cm', round(d*100)));
end
ylim([-30 0]); grid on; xlabel('Angle (deg)'); ylabel('Response (dB)');
title('(c) 8 mics at 4 kHz: grating lobes'); legend('Location', 'southwest');

exportgraphics(fig, fullfile(figdir, 'beam_analysis.png'));
fprintf('Saved figures/beam_analysis.png\n');
