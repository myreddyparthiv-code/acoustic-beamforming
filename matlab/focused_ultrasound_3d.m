%% FOCUSED_ULTRASOUND_3D  3D transcranial focused-ultrasound (TFUS) beamforming demo.
% Aims a 256-element bowl array through a real skull shape at a target, with
% and without skull correction, and writes:
%   figures/fus3d_field.png      slices and a 3D view of both cases
%   figures/fus3d_profiles.png   pressure along (z) and across the beam, firing delays, skull phase error
%   figures/fus3d_layout.png     spiral vs regular-grid element layout (grating lobes)
%   figures/fus3d_results.csv    the numbers, as a table for the report
%   slicer/data/                 volumes + scene.json for 3D Slicer (see slicer/README.md)
%
% Run: open this file in MATLAB and press Run (about a minute on a 1 mm grid).
% Physics lives in functions/fus3d_*.m.

here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, 'functions'));
figdir  = fullfile(here, '..', 'figures');
datadir = fullfile(here, '..', 'slicer', 'data');
if ~exist(figdir, 'dir'),  mkdir(figdir);  end
if ~exist(datadir, 'dir'), mkdir(datadir); end

%% Settings you can change
dx = 1e-3;                                 % grid spacing (m); 2e-3 runs about 8x faster
S  = fus3d_setup(dx=dx);
az = S.pose0(1);  el = S.pose0(2);  dist = S.pose0(3);   % where the transducer sits: angles (deg) and distance (m)
target = S.target0;                        % planned focus [x y z] (m)
% (the defaults live in functions/fus3d_setup.m; to try something else, write e.g.  az = 60;  here)

%% 1) Simulate three cases: no skull, skull without correction, skull with correction
T = fus3d_pose(az, el, dist);
tic
[~,     i_free] = fus3d_simulate(S, T, target, false, skull=false, volume=false);
[P_off, i_off]  = fus3d_simulate(S, T, target, false);
[P_on,  i_on]   = fus3d_simulate(S, T, target, true);
m_free = fus3d_metrics(S, [],    i_free);
m_off  = fus3d_metrics(S, P_off, i_off);
m_on   = fus3d_metrics(S, P_on,  i_on);
fprintf('Simulated %d elements on a %d x %d x %d grid in %.1f s\n', S.n_el, S.sz, toc);

M = [m_free, m_off, m_on];                 % struct array: M(2).peak is the uncorrected peak, etc.
lat = vertcat(M.lateral);                  % 3 x 2: the two widths across the beam for each case
results = table( ...
    ["free field (no skull)"; "skull, no correction"; "skull, corrected"], ...
    [M.peak]'/1e6, [M.error_mm]', lat(:,1), lat(:,2), [M.axial]', [M.volume]', [M.isppa]', [M.mi]', ...
    'VariableNames', {'case', 'peak_MPa', 'target_error_mm', 'lateral1_mm', 'lateral2_mm', ...
                      'axial_mm', 'focal_volume_mm3', 'Isppa_W_cm2', 'MI'});
disp(results);
writetable(results, fullfile(figdir, 'fus3d_results.csv'));
fprintf('Skull phase error across the aperture: %.0f deg peak-to-peak\n', ...
        rad2deg(S.w * (max(i_on.t_skull) - min(i_on.t_skull))));

%% 2) Figure: slices through the planned target, and a 3D view
ref = m_on.peak;                           % 0 dB = corrected peak, so both rows use the same scale
[~, ix] = min(abs(S.gx - target(1)));      % grid indices of the slices through the target
[~, iy] = min(abs(S.gy - target(2)));
[~, iz] = min(abs(S.gz - target(3)));
rows = {P_off, m_off, i_off, 'A  Skull correction OFF'
        P_on,  m_on,  i_on,  'B  Skull correction ON'};

fig = figure('Position', [40 40 1560 760]);  theme(fig, 'light');
tl  = tiledlayout(fig, 2, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
for r = 1:2
    [P, m, info, name] = rows{r, :};
    dB = 20*log10(P / ref);                % NaN outside the brain stays NaN
    % P is indexed (ix,iy,iz); imagesc wants rows = vertical axis, so each slice is transposed (.')
    ax = nexttile(tl);
    show_slice(ax, S.gx, S.gy, dB(:,:,iz).', S.bone_grid(:,:,iz).', target([1 2]), m.focus([1 2]), 'x (mm)', 'y (mm)');
    title(ax, sprintf('%s:  x-y slice', name));  ax.TitleHorizontalAlignment = 'left';
    ax = nexttile(tl);
    show_slice(ax, S.gx, S.gz, squeeze(dB(:,iy,:)).', squeeze(S.bone_grid(:,iy,:)).', target([1 3]), m.focus([1 3]), 'x (mm)', 'z (mm)');
    title(ax, 'x-z slice');
    ax = nexttile(tl);
    show_slice(ax, S.gy, S.gz, squeeze(dB(ix,:,:)).', squeeze(S.bone_grid(ix,:,:)).', target([2 3]), m.focus([2 3]), 'y (mm)', 'z (mm)');
    title(ax, 'y-z slice');
    cb = colorbar(ax);  cb.Label.String = 'dB re. corrected peak';
    ax = nexttile(tl);
    show_3d(ax, S, P, m, info, az);
    title(ax, sprintf('peak %.2f MPa, %.1f mm off target', m.peak/1e6, m.error_mm));
end
exportgraphics(fig, fullfile(figdir, 'fus3d_field.png'), 'Resolution', 200);
fprintf('Saved figures/fus3d_field.png\n');

%% 3) Figure: the beam along its axis (z) and across it, the firing delays, the skull's phase error
apex = T(1:3,4).';
u  = (target - apex) / norm(target - apex);          % beam direction: bowl apex -> planned target
v  = T(1:3,1).';   v = v - (v*u.')*u;   v = v/norm(v);   % a direction across the beam
v2 = cross(u, v);                                     % the other direction across the beam
z  = (0.030:0.0002:0.240)';                           % distance from the apex along the beam (m)
x  = (-0.020:0.0001:0.020)';                          % distance across the beam, through the target (m)
z_pts = apex + z.*u;      x_pts = target + x.*v;
z_reg = fus3d_region(S, z_pts);   x_reg = fus3d_region(S, x_pts);
infos = {i_free, i_off, i_on};
names = {'free field (no skull)', 'skull, no correction', 'skull, corrected'};
cols  = {[0.45 0.45 0.45], [0.80 0.33 0.10], [0.12 0.35 0.55]};
z_target = norm(target - apex);

fig = figure('Position', [40 40 1560 400]);  theme(fig, 'light');
tl  = tiledlayout(fig, 1, 4, 'TileSpacing', 'compact', 'Padding', 'compact');

ax = nexttile(tl);  hold(ax, 'on');
bone = z(z_reg == 1);                                 % where the beam axis is inside bone
if ~isempty(bone)
    xregion(ax, min(bone)*1e3, max(bone)*1e3, 'FaceColor', [0.6 0.6 0.6], 'FaceAlpha', 0.3, 'HandleVisibility', 'off');
    text(ax, mean(bone)*1e3, 0.7, 'skull', 'Rotation', 90, 'HorizontalAlignment', 'center', 'FontSize', 8, 'Color', [0.3 0.3 0.3]);
end
for c = 1:3
    pz = abs(fus3d_field(S, z_pts, infos{c}.el, infos{c}.w)) / 1e6;
    if c > 1, pz(z_reg ~= 2) = NaN; end               % with a skull, the model only describes the brain
    plot(ax, z*1e3, pz, 'Color', cols{c}, 'LineWidth', 1.5, 'DisplayName', names{c});
end
xline(ax, z_target*1e3, 'k:', 'target', 'LabelOrientation', 'horizontal', 'LabelVerticalAlignment', 'middle', ...
      'LabelHorizontalAlignment', 'left', 'FontSize', 8, 'HandleVisibility', 'off');
p_top = 1.35 * m_free.peak / 1e6;                     % head-room above the tallest curve, so the legend covers nothing
ylim(ax, [0 p_top]);
grid(ax, 'on');  xlabel(ax, 'Distance from transducer along the beam, z (mm)');  ylabel(ax, 'Pressure (MPa)');
title(ax, 'A  Axial (z) profile');  ax.TitleHorizontalAlignment = 'left';
legend(ax, 'Location', 'northeast', 'FontSize', 7);

ax = nexttile(tl);  hold(ax, 'on');
for c = 1:3
    px = abs(fus3d_field(S, x_pts, infos{c}.el, infos{c}.w)) / 1e6;
    if c > 1, px(x_reg ~= 2) = NaN; end
    plot(ax, x*1e3, px, 'Color', cols{c}, 'LineWidth', 1.5);
end
ylim(ax, [0 p_top]);                                  % same scale as panel A, so the two can be compared by eye
grid(ax, 'on');  xlabel(ax, 'Distance across the beam (mm)');  ylabel(ax, 'Pressure (MPa)');
title(ax, 'B  Lateral profile at the target');  ax.TitleHorizontalAlignment = 'left';

ax = nexttile(tl);
scatter(ax, S.el_local(:,1)*1e3, S.el_local(:,2)*1e3, 28, i_off.delays*1e6, 'filled');
axis(ax, [-97 97 -97 97]);  axis(ax, 'square');  box(ax, 'on');  xlabel(ax, 'Element x (mm)');  ylabel(ax, 'Element y (mm)');
cb = colorbar(ax);  cb.Label.String = 'Firing delay (\mus)';
title(ax, 'C  Focusing law: firing delays');  ax.TitleHorizontalAlignment = 'left';

ax = nexttile(tl);
% A time shift t is a phase of 360*f0*t degrees. Shown relative to the average element.
skull_deg = -360 * S.f0 * (i_on.t_skull - mean(i_on.t_skull));
scatter(ax, S.el_local(:,1)*1e3, S.el_local(:,2)*1e3, 28, skull_deg, 'filled');
axis(ax, [-97 97 -97 97]);  axis(ax, 'square');  box(ax, 'on');  xlabel(ax, 'Element x (mm)');  ylabel(ax, 'Element y (mm)');
cb = colorbar(ax);  cb.Label.String = 'Phase error from skull (deg)';
title(ax, 'D  What the skull does to each element');  ax.TitleHorizontalAlignment = 'left';
exportgraphics(fig, fullfile(figdir, 'fus3d_profiles.png'), 'Resolution', 200);
fprintf('Saved figures/fus3d_profiles.png\n');

%% 4) Figure: why the elements sit on a spiral (no skull, same target)
% The elements are about 10 mm apart, more than 3 wavelengths. On a regular
% grid that spacing gives grating lobes, exactly like mics spaced wider than
% lambda/2. A spiral has no repeating spacing, so the lobes cannot build up.
Sg = fus3d_setup(dx=4e-3, layout="grid");            % only the element layout matters here, so a coarse grid is fine
[~, i_grid] = fus3d_simulate(Sg, T, target, false, skull=false, volume=false);
q = -0.050:0.0005:0.050;                             % a 100 x 100 mm plane across the beam, through the target
[Q1, Q2] = ndgrid(q, q);
plane = target + Q1(:).*v + Q2(:).*v2;
A_spiral = reshape(abs(fus3d_field(S,  plane, i_free.el, i_free.w)), size(Q1));
A_grid   = reshape(abs(fus3d_field(Sg, plane, i_grid.el, i_grid.w)), size(Q1));
lobe = S.lambda * z_target / Sg.el_pitch;            % expected grating-lobe distance: lambda * depth / spacing

fig = figure('Position', [40 40 1400 400]);  theme(fig, 'light');
tl  = tiledlayout(fig, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
layouts = {A_spiral, sprintf('A  Spiral layout (%d elements)', S.n_el)
           A_grid,   sprintf('B  Regular grid (%d elements, %.1f mm apart)', Sg.n_el, Sg.el_pitch*1e3)};
for c = 1:2
    ax = nexttile(tl);
    imagesc(ax, q*1e3, q*1e3, 20*log10(layouts{c,1}.' / max(layouts{c,1}(:))));
    set(ax, 'YDir', 'normal');  axis(ax, 'image');  colormap(ax, hot);  clim(ax, [-30 0]);
    xlabel(ax, 'Across the beam, direction 1 (mm)');  ylabel(ax, 'Direction 2 (mm)');
    title(ax, layouts{c,2});  ax.TitleHorizontalAlignment = 'left';
    if c == 2, cb = colorbar(ax);  cb.Label.String = 'dB re. peak'; end
end
ax = nexttile(tl);  hold(ax, 'on');
mid = ceil(numel(q)/2);
plot(ax, q*1e3, 20*log10(A_grid(:,mid)   / max(A_grid(:))),   'Color', cols{2}, 'LineWidth', 1.3, 'DisplayName', 'regular grid');
plot(ax, q*1e3, 20*log10(A_spiral(:,mid) / max(A_spiral(:))), 'Color', cols{3}, 'LineWidth', 1.3, 'DisplayName', 'spiral');
xline(ax, [-lobe lobe]*1e3, 'k:', 'HandleVisibility', 'off');
text(ax, lobe*1e3, -3, ' \lambda z / d', 'FontSize', 8);
ylim(ax, [-40 0]);  grid(ax, 'on');  xlabel(ax, 'Across the beam (mm)');  ylabel(ax, 'Pressure (dB re. peak)');
title(ax, 'C  Cut through the focus');  ax.TitleHorizontalAlignment = 'left';
legend(ax, 'Location', 'south', 'FontSize', 7);
exportgraphics(fig, fullfile(figdir, 'fus3d_layout.png'), 'Resolution', 200);
fprintf('Saved figures/fus3d_layout.png\n');
side = abs(q) > 0.010;                               % everything more than 10 mm from the focus
fprintf('Highest lobe more than 10 mm from the focus: spiral %.1f dB, grid %.1f dB (grating lobes expected at +/-%.0f mm)\n', ...
        20*log10(max(A_spiral(side, mid)) / max(A_spiral(:))), 20*log10(max(A_grid(side, mid)) / max(A_grid(:))), lobe*1e3);

%% 5) Export for 3D Slicer (millimetres and kPa)
origin = [S.gx(1), S.gy(1), S.gz(1)] * 1e3;          % position of voxel (1,1,1)
% A CT-like picture of the head: water 0, brain 40, bone 1000. Cubes that are
% only partly bone get a value in between, which makes the surface Slicer
% draws at "500" smooth instead of stepped.
ct = int16(round(1000*S.bone_grid + 40*S.brain_grid));
write_nrrd(fullfile(datadir, 'head_ct.nrrd'), ct, origin, S.dx*1e3);
% The brain cavity on its own (0..255), so Slicer can draw the brain as a surface.
write_nrrd(fullfile(datadir, 'head_brain.nrrd'), uint8(round(255*S.brain_grid)), origin, S.dx*1e3);
% The pressure is only defined inside the brain, so only the box around the
% brain is written (that halves the file size).
bx = find(any(S.brain, [2 3]));   by = find(any(S.brain, [1 3]));   bz = find(any(S.brain, [1 2]));
bx = bx(1):bx(end);   by = by(1):by(end);   bz = bz(1):bz(end);       % index ranges of the brain's bounding box
origin_p = [S.gx(bx(1)), S.gy(by(1)), S.gz(bz(1))] * 1e3;
files = {'pressure_uncorrected_kPa.nrrd', 'pressure_corrected_kPa.nrrd'};
vols  = {P_off, P_on};   mm = {m_off, m_on};   label = {'skull, no correction', 'skull, corrected'};
% scene.json tells the Slicer scripts what the files are and where everything sits.
% The elements are given in the transducer's own frame; transducer_to_head (a
% 4x4 matrix, rotation plus shift in mm) places them on the head.
scene = struct('units', 'mm and kPa', 'f0_kHz', S.f0/1e3, 'target_mm', target*1e3, ...
               'pose', struct('az_deg', az, 'el_deg', el, 'dist_mm', dist*1e3), ...
               'transducer_to_head', [T(1:3,1:3), T(1:3,4)*1e3; 0 0 0 1], ...
               'elements_local_mm', S.el_local*1e3, 'head_ct', 'head_ct.nrrd', 'head_brain', 'head_brain.nrrd', ...
               'head_source', S.head_source, 'cases', []);
ii = {i_off, i_on};
for c = 1:2
    V = single(vols{c}(bx, by, bz) / 1e3);   V(isnan(V)) = 0;    % kPa; outside the brain is written as 0
    write_nrrd(fullfile(datadir, files{c}), V, origin_p, S.dx*1e3);
    k = struct('name', label{c}, 'file', files{c}, 'peak_kPa', mm{c}.peak/1e3, 'focus_mm', mm{c}.focus*1e3, ...
               'error_mm', mm{c}.error_mm, 'lateral_mm', mm{c}.lateral, 'axial_mm', mm{c}.axial, ...
               'isppa_W_cm2', mm{c}.isppa, 'mi', mm{c}.mi, 'delays_us', ii{c}.delays.'*1e6);
    scene.cases = [scene.cases, k];
end
fid = fopen(fullfile(datadir, 'scene.json'), 'w');
fprintf(fid, '%s', jsonencode(scene, PrettyPrint=true));
fclose(fid);
fprintf('Wrote 4 volumes and scene.json to slicer/data (open them with slicer/fus_scene.py)\n');

%% ---------------- plot helpers (local functions must come last in a script) ----------------
function show_slice(ax, gu, gv, dB, skull, target2, focus2, xl, yl)
% One slice in dB on a black background, with the skull outline and the two markers.
% "skull" is the bone fraction (0..1) in this slice; its 0.5 contour is the bone surface.
imagesc(ax, gu*1e3, gv*1e3, dB, 'AlphaData', ~isnan(dB));
set(ax, 'YDir', 'normal', 'Color', 'k');  axis(ax, 'image');
axis(ax, [-105 105 -105 105]);            % the same 210 mm window in every panel (the jaw and neck are left out)
colormap(ax, hot);  clim(ax, [-24 0]);
hold(ax, 'on');
contour(ax, gu*1e3, gv*1e3, double(skull), [0.5 0.5], 'w', 'LineWidth', 0.6);   % edges of the bone layer
plot(ax, target2(1)*1e3, target2(2)*1e3, 'g+', 'MarkerSize', 12, 'LineWidth', 1.8);
plot(ax, focus2(1)*1e3,  focus2(2)*1e3,  'cx', 'MarkerSize', 10, 'LineWidth', 1.8);
hold(ax, 'off');
xlabel(ax, xl);  ylabel(ax, yl);
end

function show_3d(ax, S, P, m, info, az)
% Skull as a see-through surface, elements as dots, and the -6 dB focus as a red surface.
hold(ax, 'on');
% Every 2nd cube is enough for a background shape and draws much faster.
k1 = 1:2:S.sz(1);   k2 = 1:2:S.sz(2);   k3 = 1:2:S.sz(3);
bone = isosurface(S.gx(k1)*1e3, S.gy(k2)*1e3, S.gz(k3)*1e3, permute(S.bone_grid(k1,k2,k3), [2 1 3]), 0.5);
patch(ax, bone, 'FaceColor', [0.80 0.80 0.75], 'EdgeColor', 'none', 'FaceAlpha', 0.15);
plot3(ax, info.el(:,1)*1e3, info.el(:,2)*1e3, info.el(:,3)*1e3, '.', 'Color', [0 0.55 0.75], 'MarkerSize', 6);
for n = 1:12:S.n_el                                   % a few rays, to show the beam converging
    plot3(ax, [info.el(n,1) m.focus(1)]*1e3, [info.el(n,2) m.focus(2)]*1e3, [info.el(n,3) m.focus(3)]*1e3, ...
          'Color', [0 0.55 0.75 0.25]);
end
V = P;  V(isnan(V)) = 0;
% isosurface expects V(y,x,z), so swap the first two dimensions of our V(x,y,z)
fv = isosurface(S.gx*1e3, S.gy*1e3, S.gz*1e3, permute(V, [2 1 3]), m.peak/2);
patch(ax, fv, 'FaceColor', [0.85 0.10 0.10], 'EdgeColor', 'none');
% Green ring = planned target. A ring (not a filled marker) leaves the red focus visible inside it.
plot3(ax, info.target(1)*1e3, info.target(2)*1e3, info.target(3)*1e3, 'o', 'Color', [0 0.7 0], 'MarkerSize', 12, 'LineWidth', 1.2);
hold(ax, 'off');
view(ax, az + 75, 18);  axis(ax, 'equal');  zlim(ax, [-110 170]);  grid(ax, 'on');
camlight(ax);  lighting(ax, 'gouraud');
xlabel(ax, 'x (mm)');  ylabel(ax, 'y (mm)');  zlabel(ax, 'z (mm)');
end
