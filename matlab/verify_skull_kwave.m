%% VERIFY_SKULL_KWAVE  Checks the skull formula against a full-wave simulation (k-Wave).
% functions/fus3d_skull_layer.m says what a flat bone plate does to a wave that
% hits it at an angle: how much gets through and how much earlier it arrives.
% That is a textbook formula. This script tests it against k-Wave, which
% makes no such shortcut: it solves the wave equation on a grid, step by step
% in time, and the reflections, echoes and bending simply happen.
%
% Set-up (2D): a plane 500 kHz wave travels in +x through water. A bone plate
% 6.5 mm thick stands in its way, tilted by 0, 10, 20 or 28 degrees. Behind
% the plate we record the wave, once with the plate and once without, and
% compare the two: the ratio of amplitudes and the difference in phase.
%
% What this does and does not show: k-Wave here treats bone as a fluid, the
% same assumption our formula makes. So agreement means "the formula is the
% right answer for a fluid plate", not "real skull behaves like this".
% Shear waves in bone and the curved, layered real skull are outside both.
%
% Needs the k-Wave toolbox (k-wave.org, free). Takes about 20 minutes on a laptop
% (five k-Wave runs of about 4 minutes each).
% Saves figures/verify_skull_kwave.png

here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, 'functions'));
figdir = fullfile(here, '..', 'figures');
if isempty(which('kspaceFirstOrder2D'))
    error('k-Wave is not on the MATLAB path. Install it from k-wave.org (Add-Ons > Get Add-Ons > "k-Wave").');
end
S = fus3d_setup(dx=4e-3);                    % only the constants are used (speeds, densities, absorption)

%% Grid and time steps
dx = 0.2e-3;                                 % 0.2 mm: 15 grid points per wavelength in water
Nx = 512;   Ny = 768;                        % 102 x 154 mm
kgrid  = kWaveGrid(Nx, dx, Ny, dx);          % k-Wave's grid object; x is the first index, as in our model
period = 1 / S.f0;                           % 2 microseconds
dt = period / 140;                           % 140 time steps per cycle (stable for the fast bone)
t_end = 110e-6;                              % long enough for the echoes inside the plate to settle
Nt = round(t_end / dt);
kgrid.setTime(Nt, dt);
t = (0:Nt-1) * dt;

%% Source: every grid point on one line x = const pushes in step -> a plane wave
source.p_mask = false(Nx, Ny);
source.p_mask(30, :) = true;
ramp = min(t / (4*period), 1);               % fade in over 4 cycles so no sharp click is sent
source.p = ramp .* sin(2*pi*S.f0*t);

%% Where we listen: 41 points on the centre line, 20 to 28 mm behind the plate's centre
ix_mid = Nx/2;   iy_mid = Ny/2;
sensor.mask = false(Nx, Ny);
sensor.mask(ix_mid + (100:140), iy_mid) = true;

%% Runs: one without the plate, then one per tilt angle
h_plate = 6.5e-3;                            % plate thickness (m), typical of the skull where the beam crosses it
angles  = [0 10 20 28];                      % tilt (deg). The critical angle is 32 deg: beyond it almost nothing passes
[X, Y]  = ndgrid(((1:Nx) - ix_mid)*dx, ((1:Ny) - iy_mid)*dx);
args = {'PlotSim', false, 'DataCast', 'single', 'PMLSize', 20};
amp_ref = run_case(kgrid, source, sensor, S, false(Nx, Ny), t, args);
W_kwave = zeros(size(angles));   spread = zeros(size(angles));
for i = 1:numel(angles)
    th = angles(i);
    plate = abs(X*cosd(th) + Y*sind(th)) < h_plate/2;     % all points within half a thickness of a tilted line
    a = run_case(kgrid, source, sensor, S, plate, t, args);
    ratio      = a ./ amp_ref;                            % complex: its size is the amplitude ratio, its angle the phase change
    W_kwave(i) = mean(ratio);
    spread(i)  = max(abs(ratio - mean(ratio)));           % how much the 41 points disagree among themselves
end

%% The formula, for the same plate
% fus3d_skull_layer wants the bone length along the slanted ray, L = h / cos(angle).
th_fine = (0:0.25:45)';
[t_f, a_f] = fus3d_skull_layer(S, h_plate ./ cosd(th_fine), cosd(th_fine));
[t_m, a_m] = fus3d_skull_layer(S, h_plate ./ cosd(angles(:)), cosd(angles(:)));
W_model = a_m .* exp(-1j * S.w * t_m);                    % a time shift t is a phase of -w*t
% The earlier, simpler rule, for comparison in the figure
t_old = (h_plate ./ cosd(th_fine)) * (1/S.c_skull - 1/S.c_tissue);
a_old = S.T_interface * 10.^(-S.alpha_skull * (h_plate ./ cosd(th_fine) * 100) / 20);

%% Compare
d_amp   = abs(W_kwave(:)) - abs(W_model);
d_phase = rad2deg(angle(W_kwave(:) ./ W_model));          % phase difference, wrapped to -180..180
fprintf('\n tilt   through-fraction        phase change (deg)\n');
fprintf(' (deg)  k-Wave  formula  diff   k-Wave   formula  diff\n');
for i = 1:numel(angles)
    fprintf(' %4.0f   %.3f   %.3f  %+.3f   %7.1f  %7.1f  %+5.1f\n', angles(i), abs(W_kwave(i)), abs(W_model(i)), d_amp(i), ...
            rad2deg(angle(W_kwave(i))), rad2deg(angle(W_model(i))), d_phase(i));
end
fprintf(' (the 41 listening points agree with each other to within %.3f)\n', max(spread));
% Pass marks chosen before the first run: amplitude within 0.03, phase within 10 degrees.
ok = all(abs(d_amp) < 0.03) && all(abs(d_phase) < 10);
if ok, tag = 'PASS'; else, tag = 'FAIL'; end
fprintf('%s  largest difference: %.3f in amplitude, %.1f deg in phase\n', tag, max(abs(d_amp)), max(abs(d_phase)));

%% Figure
fig = figure('Position', [100 100 900 340]);  theme(fig, 'light');
tl  = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
ax = nexttile(tl);  hold(ax, 'on');
plot(ax, th_fine, a_old, '--', 'Color', [0.6 0.6 0.6], 'LineWidth', 1.2);
plot(ax, th_fine, a_f, 'Color', [0.12 0.35 0.55], 'LineWidth', 1.5);
plot(ax, angles, abs(W_kwave), 'o', 'Color', [0.80 0.33 0.10], 'MarkerFaceColor', [0.80 0.33 0.10], 'MarkerSize', 6);
xline(ax, asind(S.c_tissue/S.c_skull), 'k:', 'critical angle', 'FontSize', 8, 'LabelVerticalAlignment', 'top');
ylim(ax, [0 1]);  grid(ax, 'on');  xlabel(ax, 'Angle of incidence (deg)');  ylabel(ax, 'Fraction of pressure that gets through');
title(ax, 'A  Amplitude');  ax.TitleHorizontalAlignment = 'left';
legend(ax, 'earlier straight-ray rule', 'plate formula (this model)', 'k-Wave (full wave)', 'Location', 'southwest', 'FontSize', 8);
ax = nexttile(tl);  hold(ax, 'on');
plot(ax, th_fine, -360*S.f0*t_old, '--', 'Color', [0.6 0.6 0.6], 'LineWidth', 1.2);
plot(ax, th_fine, -360*S.f0*t_f, 'Color', [0.12 0.35 0.55], 'LineWidth', 1.5);
% k-Wave only gives the phase between -180 and 180; put each point on the same turn as the formula
ph_k = -360*S.f0*t_m + d_phase;
plot(ax, angles, ph_k, 'o', 'Color', [0.80 0.33 0.10], 'MarkerFaceColor', [0.80 0.33 0.10], 'MarkerSize', 6);
xline(ax, asind(S.c_tissue/S.c_skull), 'k:');
grid(ax, 'on');  xlabel(ax, 'Angle of incidence (deg)');  ylabel(ax, 'Phase advance caused by the plate (deg)');
title(ax, 'B  Phase');  ax.TitleHorizontalAlignment = 'left';
exportgraphics(fig, fullfile(figdir, 'verify_skull_kwave.png'), 'Resolution', 200);
fprintf('Saved figures/verify_skull_kwave.png\n');
assert(ok, 'The plate formula and k-Wave differ by more than the pass marks.');

%% ---- local function ----
function amp = run_case(kgrid, source, sensor, S, plate, t, args)
% Runs k-Wave once and returns the complex amplitude at each listening point.
% plate : true where the grid point is bone.
medium.sound_speed = S.c_tissue * ones(size(plate));    medium.sound_speed(plate) = S.c_skull;
medium.density     = S.rho_tissue * ones(size(plate));  medium.density(plate)     = S.rho_skull;
% k-Wave writes absorption as  a0 * f^y  (dB/cm, f in MHz). With y = 1.5,
% a0 = 4 / 0.5^1.5 gives our 4 dB/cm at 0.5 MHz. Water: none.
medium.alpha_power = 1.5;
medium.alpha_coeff = zeros(size(plate));                medium.alpha_coeff(plate) = S.alpha_skull / 0.5^1.5;
medium.alpha_mode  = 'no_dispersion';                   % keep the bone's speed exactly at c_skull
data = kspaceFirstOrder2D(kgrid, medium, source, sensor, args{:});   % points x time steps
% Complex amplitude over the last 10 whole cycles: multiply by exp(-j*w*t) and
% average. This is one bin of a Fourier transform, the same idea as a lock-in.
n_per = round(1 / (S.f0 * (t(2) - t(1))));              % time steps per cycle (140)
last  = numel(t) - 10*n_per + 1 : numel(t);
amp   = 2 * mean(double(data(:, last)) .* exp(-1j * S.w * t(last)), 2);
end
