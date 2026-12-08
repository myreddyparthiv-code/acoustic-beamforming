function ai_export_dataset(n_setups)
%AI_EXPORT_DATASET  Writes the skull-correction training data to plain files for Python.
%   ai_export_dataset            1500 set-ups (the same ones ai_skull_correction.m uses)
%   ai_export_dataset(6000)      more data: the first 1500 stay the same, the rest are new
%
% Why: MATLAB makes the data (it owns the physics), but trying out network
% designs is easier in Python/PyTorch, which also runs on Google Colab and on
% cloud machines. So this script only simulates and saves; ai/train.py trains.
%
% Writes two files into  ai/data/ :
%   skull_rays.bin   one row of 8 numbers per ray, 4-byte floats, rows one after another:
%                      1-3  element position x y z (m, head coordinates)
%                      4-6  target position x y z (m)
%                      7    skull time shift (microseconds)  <- what the network learns
%                      8    weight: pressure this element delivers to the target (Pa)
%   skull_rays.json  how to read the .bin file, and which set-ups are train / validation / test
%
% Takes about 10 ms per set-up. Run from the matlab/ folder.
arguments
    n_setups (1,1) double {mustBeInteger, mustBeGreaterThanOrEqual(n_setups, 1500)} = 1500
end
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, 'functions'));
outdir = fullfile(here, '..', 'ai', 'data');
if ~exist(outdir, 'dir'), mkdir(outdir); end
rng(1);                                      % same seed and same order of random draws as ai_skull_correction.m

S = fus3d_setup(dx=4e-3);                    % only the head model and the element layout are used
rows = zeros(S.n_el, 8, n_setups, 'single'); % 256 rays x 8 numbers x set-ups
tic
for i = 1:n_setups
    pose = [-180 + 360*rand, 15 + 65*rand, 0.135 + 0.025*rand];   % azimuth (deg), elevation (deg), distance (m)
    while true                               % draw targets until one is inside the brain
        t = 0.030 * (2*rand(1, 3) - 1);
        if norm(t) <= 0.030 && fus3d_region(S, t) == 2, break; end
    end
    T = fus3d_pose(pose(1), pose(2), pose(3));
    [~, info] = fus3d_simulate(S, T, t, true, volume=false);
    % Pressure each element delivers to the target on its own: free-field
    % strength times what the skull lets through. Python uses it to work out
    % how much pressure a set of predicted time shifts would give.
    g = abs(fus3d_propagator(S, t, info.el)).' .* info.amp;
    rows(:, :, i) = [info.el, repmat(t, S.n_el, 1), info.t_skull * 1e6, g];
end
fprintf('Simulated %d set-ups (%d rays) in %.0f s\n', n_setups, n_setups * S.n_el, toc);

% Rows of the file = rays, set-up after set-up. permute puts the 8 numbers of
% one ray next to each other, because fwrite walks through the array column by column.
fid = fopen(fullfile(outdir, 'skull_rays.bin'), 'w');
fwrite(fid, permute(rows, [2 1 3]), 'single');
fclose(fid);

% Split BY SET-UP (as in ai_skull_correction.m), numbered from 0 for Python.
meta = struct('file', 'skull_rays.bin', 'dtype', 'float32 little-endian', 'n_columns', 8, ...
    'columns', {{'el_x_m','el_y_m','el_z_m','target_x_m','target_y_m','target_z_m','t_skull_us','weight_Pa'}}, ...
    'n_setups', n_setups, 'rays_per_setup', S.n_el, 'f0_Hz', S.f0, ...
    'val_setups', [1200 1299], 'test_setups', [1300 1499], ...
    'note', 'val/test are first..last set-up (0-based, inclusive); every other set-up is training data. One skull, one model: see README.');
fid = fopen(fullfile(outdir, 'skull_rays.json'), 'w');
fprintf(fid, '%s', jsonencode(meta, PrettyPrint=true));
fclose(fid);
d = dir(fullfile(outdir, 'skull_rays.bin'));
fprintf('Saved ai/data/skull_rays.bin (%.1f MB) and skull_rays.json\n', d.bytes / 1e6);
end
