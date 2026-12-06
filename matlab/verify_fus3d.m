%% VERIFY_FUS3D  Checks the 3D focused-ultrasound model against answers known in advance.
% A simulation is only worth plotting if it gets the easy cases right. Each
% check below compares the model with something worked out independently (a
% textbook formula, or a slower brute-force calculation) and prints PASS or
% FAIL with the two numbers side by side.
%
%   1) Calibration    pressure at the bowl's natural focus equals p_free
%   2) Focal spot     size along and across the beam matches O'Neil's solution for a bowl
%   3) Skull rays     bone crossed by a ray matches the skull meshes, and a brute-force count
%   4) Focusing law   with the firing delays, every wave reaches the target at the same instant
%   5) Correction     the corrected focus is on target, at the predicted pressure
%   6) Superposition  p = E*w, stored in single precision, equals the direct sum (the live Slicer link uses this)
%   7) Clock          rounding the delays to a 2 MHz clock costs what the sinc rule says
%   8) Bone plate     the skull formula gives the textbook answers in two cases known by heart
%   (The skull formula is also checked against a full-wave solver: verify_skull_kwave.m, 20 minutes.)
%
% Run: open this file in MATLAB and press Run (or type  verify_fus3d  in the
% matlab/ folder). Takes about a minute. No toolboxes needed.
% Also saves figures/verify_fus3d.png (model vs O'Neil).

here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, 'functions'));
figdir = fullfile(here, '..', 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end

S = fus3d_setup(dx=2e-3);                    % a 2 mm grid is plenty: the checks use exact points, not the grid
T = fus3d_pose(S.pose0(1), S.pose0(2), S.pose0(3));   % same transducer position as focused_ultrasound_3d.m
apex = T(1:3,4).';                           % centre of the bowl (m). The .' turns a column into a row
u    = T(1:3,3).';                           % the direction the bowl points (unit vector)
v    = T(1:3,1).';                           % one direction across the beam
gf   = apex + S.roc*u;                       % geometric focus: one radius of curvature in front of the bowl
target = S.target0;                          % the off-centre target used in the demo (m)
ok = false(1, 0);                            % one true/false per check, filled in as we go

%% 1) Calibration: no skull, aim at the geometric focus
% Every element is exactly one radius of curvature from this point, so no
% delays are needed and all 256 waves add up fully. fus3d_setup scaled the sum
% so that this pressure is S.p_free.
[~, info] = fus3d_simulate(S, T, gf, false, skull=false, volume=false);
p_gf = abs(fus3d_field(S, gf, info.el, info.w));
ok(end+1) = report('1 Calibration', abs(p_gf/S.p_free - 1) < 1e-9 && max(info.delays) < 1e-12, ...
    '%.6f MPa at the geometric focus (expected %.6f); largest firing delay %.1e s (expected 0)', ...
    p_gf/1e6, S.p_free/1e6, max(info.delays));

%% 2) Focal spot against O'Neil's solution
% O'Neil (1949) solved the field of a bowl whose whole surface vibrates
% evenly. On the beam axis, at distance z from the bowl, the pressure is
% proportional to
%        | 2/(1 - z/R) * sin( k*(B - z)/2 ) |
% R = radius of curvature, B = distance from that point to the bowl's rim.
% This one is exact. Across the beam at the focus he gives the Airy pattern
% |2*J1(q)/q| with q = k*a*x/R (a = half the aperture), which assumes a
% shallow bowl - ours is deep (F-number 0.83), so expect a few percent there.
a = S.aperture/2;   R = S.roc;
h = R - sqrt(R^2 - a^2);                             % depth of the bowl (m)
z = R * (0.6:0.0005:1.4)';                           % along the beam, measured from the bowl (m): 60 % to 140 % of R
x = (-0.010:0.00002:0.010)';                         % across the beam, through the focus (m)
B = sqrt((z - h).^2 + a^2);
oneil_ax = abs(2 ./ (1 - z/R) .* sin(S.k*(B - z)/2));
oneil_ax(abs(z - R) < 1e-9) = S.k*h;                 % the formula reads 0/0 exactly at the focus; this is its limit
q = S.k*a*x/R;
oneil_lat = abs(2*besselj(1, q) ./ q);               % besselj(1, q) is the Bessel function J1
oneil_lat(q == 0) = 1;                               % limit at the centre
model_ax  = abs(fus3d_field(S, apex + z.*u, info.el, info.w));
model_lat = abs(fus3d_field(S, gf   + x.*v, info.el, info.w));

w_ax  = [fwhm(z, model_ax),  fwhm(z, oneil_ax)]  * 1e3;      % mm: [model, O'Neil]
w_lat = [fwhm(x, model_lat), fwhm(x, oneil_lat)] * 1e3;
[~, i_m] = max(model_ax);   [~, i_o] = max(oneil_ax);
ok(end+1) = report('2a Axial size', abs(w_ax(1)/w_ax(2) - 1) < 0.02, ...
    '-6 dB length %.2f mm (O''Neil %.2f mm); peak %.2f mm before the geometric focus (O''Neil %.2f mm)', ...
    w_ax, (R - z(i_m))*1e3, (R - z(i_o))*1e3);
ok(end+1) = report('2b Lateral size', abs(w_lat(1)/w_lat(2) - 1) < 0.05, ...
    '-6 dB width %.2f mm (O''Neil shallow-bowl formula %.2f mm)', w_lat);

fig = figure('Position', [100 100 900 340]);  theme(fig, 'light');
tl  = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
ax = nexttile(tl);
plot(ax, z*1e3, oneil_ax/max(oneil_ax), 'Color', [0.6 0.6 0.6], 'LineWidth', 3);  hold(ax, 'on');
plot(ax, z*1e3, model_ax/max(model_ax), 'Color', [0.12 0.35 0.55], 'LineWidth', 1.2);
ylim(ax, [0 1.25]);                                  % head-room, so the legend does not sit on the curves
grid(ax, 'on');  xlabel(ax, 'Distance from the bowl along the beam, z (mm)');  ylabel(ax, 'Pressure / peak');
title(ax, 'A  Along the beam');  ax.TitleHorizontalAlignment = 'left';
legend(ax, 'O''Neil (continuous bowl)', '256-element model', 'Location', 'northeast', 'FontSize', 8);
ax = nexttile(tl);
plot(ax, x*1e3, oneil_lat, 'Color', [0.6 0.6 0.6], 'LineWidth', 3);  hold(ax, 'on');
plot(ax, x*1e3, model_lat/max(model_lat), 'Color', [0.12 0.35 0.55], 'LineWidth', 1.2);
ylim(ax, [0 1.25]);
grid(ax, 'on');  xlabel(ax, 'Distance across the beam at the focus (mm)');  ylabel(ax, 'Pressure / peak');
title(ax, 'B  Across the beam');  ax.TitleHorizontalAlignment = 'left';
exportgraphics(fig, fullfile(figdir, 'verify_fus3d.png'), 'Resolution', 200);

%% 3) Bone crossed by a ray
% (a) Against the original skull meshes. build_head_model.m worked out the
%     bone on nine lines (from 20 cm outside to the head centre) directly
%     from the mesh triangles and stored the answers in head_model.mat. The
%     model works from 1 mm cubes instead, so a small difference is expected.
%     Pass mark: 0.3 mm. That much bone shifts the phase by 17 degrees at
%     500 kHz, just under the 18 degrees (a twentieth of a cycle) that is a
%     common limit for "does not hurt the focus".
H = load(fullfile(here, 'data', 'head_model.mat'), 'check_dirs', 'check_bone_mm');
dirs  = H.check_dirs;
exact = H.check_bone_mm / 1e3;                       % mm -> m
Sr = S;   Sr.el_local = 0.2*dirs;   Sr.n_el = size(dirs, 1);   % nine pretend elements, 20 cm from the centre
[~, i_r] = fus3d_simulate(Sr, eye(4), [0 0 0], false, volume=false);
ok(end+1) = report('3a Rays vs mesh', max(abs(i_r.bone - exact)) < 3e-4, ...
    'largest difference %.2f mm, typical (rms) %.2f mm over 9 directions (bone there: %.1f to %.1f mm in the mesh)', ...
    max(abs(i_r.bone - exact))*1e3, rms(i_r.bone - exact)*1e3, min(exact)*1e3, max(exact)*1e3);

% (b) The real rays (element -> target) cross at an angle. Brute force: put
%     200 001 points along the ray and count how many fall inside bone
%     (bone fraction above one half, the same rule the model uses).
[~, i_off] = fus3d_simulate(S, T, target, false, volume=false);
pick  = round(linspace(1, S.n_el, 8));               % eight elements spread over the bowl
brute = zeros(numel(pick), 1);
s = linspace(0, 1, 200001)';
for i = 1:numel(pick)
    e   = i_off.el(pick(i), :);
    pts = e + s.*(target - e);                       % points from the element to the target
    brute(i) = mean(S.bone_frac(pts) > 0.5) * norm(target - e);      % fraction of the ray in bone x its length
end
ok(end+1) = report('3b Oblique rays', max(abs(i_off.bone(pick) - brute)) < 2e-5, ...
    'largest difference %.4f mm over 8 elements (bone crossed: %.2f to %.2f mm)', ...
    max(abs(i_off.bone(pick) - brute))*1e3, min(brute)*1e3, max(brute)*1e3);

%% 4) Focusing law: delay + travel time is the same for every element
[~, i_on] = fus3d_simulate(S, T, target, true, volume=false);
d = sqrt(sum((i_on.el - target).^2, 2));             % element-to-target distances (m)
arrive_off = i_off.delays + d/S.c_tissue;                    % uncorrected law assumes water all the way
arrive_on  = i_on.delays  + d/S.c_tissue + i_on.t_skull;     % corrected law includes the skull's time shift
[~, far] = max(d);
ok(end+1) = report('4 Focusing law', range_of(arrive_off) < 1e-12 && range_of(arrive_on) < 1e-12 && i_off.delays(far) == 0, ...
    'arrival-time spread %.1e s (uncorrected law, in water) and %.1e s (corrected law, through bone); farthest element fires first', ...
    range_of(arrive_off), range_of(arrive_on));

%% 5) Skull correction
[P_off, i_off] = fus3d_simulate(S, T, target, false);
[P_on,  i_on]  = fus3d_simulate(S, T, target, true);
m_off = fus3d_metrics(S, P_off, i_off);
m_on  = fus3d_metrics(S, P_on,  i_on);
% All waves in step at the target: their amplitudes simply add. Each element's
% own amplitude there is one column of the propagator (spreading and directivity).
predicted = sum(abs(fus3d_propagator(S, target, i_on.el)).' .* i_on.amp);
at_target = abs(fus3d_field(S, target, i_on.el, i_on.w));
ok(end+1) = report('5a Predicted peak', abs(at_target/predicted - 1) < 1e-9, ...
    '%.4f MPa at the target with correction (sum of the element amplitudes: %.4f MPa)', at_target/1e6, predicted/1e6);
ok(end+1) = report('5b Focus on target', m_on.error_mm < 0.5 && m_off.error_mm > 2*m_on.error_mm && m_on.peak > m_off.peak, ...
    'error %.2f mm with correction, %.2f mm without; peak %.3f vs %.3f MPa', ...
    m_on.error_mm, m_off.error_mm, m_on.peak/1e6, m_off.peak/1e6);

%% 6) Superposition: the field is a matrix times the element weights
% Column n of E is the field of element n on its own. Because the model is
% linear, the field of the whole array is E*w for ANY set of weights w - so E
% can be worked out once and reused. fus3d_slicer_link.m relies on this.
% The link also stores E in single precision (half the memory), so that is
% what is compared here against the ordinary double-precision sum.
pts = S.brain_pts(1:50:end, :);                      % every 50th brain point is enough for a comparison
E   = single(fus3d_propagator(S, pts, i_on.el));
p_matrix = double(E * single(i_on.w));
p_direct = fus3d_field(S, pts, i_on.el, i_on.w);
ok(end+1) = report('6 Superposition', max(abs(p_matrix - p_direct)) / max(abs(p_direct)) < 1e-4, ...
    'single-precision E*w differs from the direct sum by at most %.1e of the peak (%d points)', ...
    max(abs(p_matrix - p_direct)) / max(abs(p_direct)), size(pts, 1));

%% 7) Delay clock
fs_clock = 2e6;                                      % delays rounded to 0.5 us steps
[~, i_q] = fus3d_simulate(S, T, target, true, fs_clock=fs_clock, volume=false);
ratio = abs(fus3d_field(S, target, i_q.el, i_q.w)) / at_target;
xs    = S.f0 / fs_clock;
rule  = sin(pi*xs) / (pi*xs);                        % sinc(f0/fs): average of phase errors spread evenly over +/- half a tick
ok(end+1) = report('7 Delay clock', abs(ratio - rule) < 0.03, ...
    'pressure at the target falls to %.3f of exact with a 2 MHz clock (sinc rule: %.3f)', ratio, rule);

%% 8) The bone-plate formula in two cases with known answers
% (a) A "plate" made of water changes nothing: everything gets through, on time.
Sw = S;   Sw.c_skull = S.c_tissue;   Sw.rho_skull = S.rho_tissue;   Sw.alpha_np = 0;
[t_w, a_w] = fus3d_skull_layer(Sw, [0.005; 0.008], [1; 0.9]);
% (b) A plate without absorption that is exactly half a wavelength thick lets
%     everything through at right angles: the echoes inside cancel the
%     reflection (the reason camera lenses and sonar domes have tuned layers).
Sl = S;   Sl.alpha_np = 0;
[~, a_half]    = fus3d_skull_layer(Sl, 0.5 * S.c_skull / S.f0, 1);
[~, a_quarter] = fus3d_skull_layer(Sl, 0.25 * S.c_skull / S.f0, 1);   % a quarter wavelength is the worst case
Z1 = S.rho_tissue*S.c_tissue;   Z2 = S.rho_skull*S.c_skull;
worst = 2*Z1*Z2 / (Z1^2 + Z2^2);                     % textbook value for the quarter-wave plate
ok(end+1) = report('8 Bone plate', max(abs(a_w - 1)) < 1e-12 && max(abs(t_w)) < 1e-15 && abs(a_half - 1) < 1e-9 && abs(a_quarter - worst) < 1e-9, ...
    'water plate passes %.6f; half-wave bone plate passes %.6f (expected 1); quarter-wave passes %.4f (expected %.4f)', ...
    a_w(1), a_half, a_quarter, worst);

%% Summary
fprintf('\n%d of %d checks passed. Saved figures/verify_fus3d.png\n', sum(ok), numel(ok));
assert(all(ok), 'At least one check failed - see the FAIL lines above.');

%% ---------------- helpers (local functions must come last in a script) ----------------
function ok = report(name, ok, fmt, varargin)
% Prints one PASS/FAIL line. "varargin" collects any further inputs into a
% list, and varargin{:} hands them on to sprintf one by one.
if ok, tag = 'PASS'; else, tag = 'FAIL'; end
fprintf('%s  %-18s %s\n', tag, name, sprintf(fmt, varargin{:}));
end

function w = fwhm(s, p)
% Full width at half maximum: the distance between the two points, either
% side of the peak, where p has fallen to half its largest value (-6 dB).
[pk, i] = max(p);   half = pk/2;
lo = i;  while p(lo) > half, lo = lo - 1; end        % walk left until below half
hi = i;  while p(hi) > half, hi = hi + 1; end        % walk right until below half
% straight-line interpolation between the two samples either side of each crossing
s_lo = s(lo)   + (half - p(lo))   * (s(lo+1) - s(lo))   / (p(lo+1) - p(lo));
s_hi = s(hi-1) + (half - p(hi-1)) * (s(hi)   - s(hi-1)) / (p(hi)   - p(hi-1));
w = s_hi - s_lo;
end

function r = range_of(v)
% Largest minus smallest value.
r = max(v) - min(v);
end
