function fus3d_slicer_link(opt)
%FUS3D_SLICER_LINK  Live link: 3D Slicer asks, MATLAB answers with the focused-ultrasound field.
%   fus3d_slicer_link                  run until 3D Slicer closes (or press Ctrl+C)
%   fus3d_slicer_link(max_updates=5)   stop after 5 answers (used for testing)
%
%   Start this, then run slicer/fus_live.py in 3D Slicer (or just double-click
%   slicer/start_live.cmd, which starts both). Moving a slider or dragging the
%   target in Slicer then redraws the pressure field about ten times a second.
%
%   How the two programs talk: plain files in slicer/live/. No toolbox, no
%   network, nothing to install.
%     1. Slicer writes  request.json  {id, az_deg, el_deg, dist_mm, target_mm, correct, ai}
%     2. MATLAB sees a new id, computes, and writes
%          pressure.raw   pressure in kPa on a small grid that travels with the transducer
%          result.json    the same id, where that grid sits in the head, and the metrics
%     3. Slicer sees its id in result.json, loads pressure.raw, redraws, and
%        only then asks again. One question at a time, so neither side ever
%        reads a half-written file.
%
%   Why this is fast: the model is linear, so the field is a matrix times the
%   element weights, p = E*w (see verify_fus3d.m, check 6). Column n of E is
%   element n's own field on the grid. The grid is fixed to the transducer and
%   moves with it, so E never changes: it is computed once here, and every
%   update is one matrix product plus 256 skull rays.
%
%   All the physics stays in functions/fus3d_*.m. Slicer only draws.

arguments
    opt.folder       (1,1) string  = ""       % where the request/result files live ("" = slicer/live)
    opt.max_updates  (1,1) double  = Inf      % stop after this many answers
    opt.idle_timeout (1,1) double  = Inf      % stop after this many seconds without a request
    opt.quiet        (1,1) logical = false    % true = do not print a line for every update
    opt.net_file     (1,1) string  = ""       % network for the "AI correction" switch ("" = data/skull_net.mat)
end

here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, 'functions'));
folder = opt.folder;
if folder == "", folder = fullfile(here, '..', 'slicer', 'live'); end
if ~exist(folder, 'dir'), mkdir(folder); end
req_file = fullfile(folder, 'request.json');
res_file = fullfile(folder, 'result.json');
raw_file = fullfile(folder, 'pressure.raw');

%% One-time preparation
fprintf('Preparing the model ... ');   t0 = tic;
S = fus3d_setup(dx=4e-3);                 % only the constants, the head model and the element positions are used here

% Display grid in the transducer's own frame (beam along +z, bowl at z = 0).
% The focus is about 3 mm wide and 11 mm long, so the grid is finer across
% the beam (1 mm) than along it (2 mm). Along the beam it runs from 70 to
% 220 mm in front of the bowl, which covers the brain for every slider setting.
lx = (-22:1:22) * 1e-3;
ly = lx;
lz = (70:2:220) * 1e-3;
step = [1e-3; 1e-3; 2e-3];                % voxel size (m), same order as [lx ly lz]
[LX, LY, LZ] = ndgrid(lx, ly, lz);        % ndgrid: first index follows x, as everywhere in this project
grid_local = [LX(:), LY(:), LZ(:)];       % G x 3 list of grid points
sz = size(LX);

% E(g, n) = pressure at grid point g from element n alone, firing with weight 1.
% Stored in single precision: half the memory (about 320 MB), accurate to 1e-6.
E = complex(zeros(size(grid_local, 1), S.n_el, 'single'));
for n = 1:S.n_el
    E(:, n) = single(fus3d_propagator(S, grid_local, S.el_local(n, :), [0 0 S.roc]));   % [0 0 roc] = the point the elements face
end
fprintf('done in %.1f s (%d grid points x %d elements).\n', toc(t0), size(E));

% The neural network for the "AI correction" switch, if it has been trained
% (matlab/ai_skull_correction.m writes this file).
net_file = fullfile(here, 'data', 'skull_net.mat');
if opt.net_file ~= "", net_file = fullfile(here, opt.net_file); end   % e.g. one imported by ai_import_network.m
if exist(net_file, 'file'), A = load(net_file); else, A = []; end

% A "quit" left over from the last session must not stop this one.
last_id = [];
old = read_json(req_file);
if ~isempty(old) && isfield(old, 'quit') && old.quit
    last_id = old.id;
end
if exist(res_file, 'file'), delete(res_file); end

%% Answer requests until told to stop
fprintf('Ready. Waiting for 3D Slicer (slicer/fus_live.py). Press Ctrl+C to stop.\n');
n_done = 0;   t_idle = tic;
while n_done < opt.max_updates && toc(t_idle) < opt.idle_timeout
    req = read_json(req_file);
    if isempty(req) || isequal(req.id, last_id)
        % Nothing new. Look again soon: every 5 ms while the user is busy
        % (snappier), every 50 ms after 2 quiet seconds (less work for the PC).
        if toc(t_idle) < 2, pause(0.005); else, pause(0.05); end
        continue                          % "continue" jumps back to the top of the while loop
    end
    last_id = req.id;   t_idle = tic;
    if isfield(req, 'quit') && req.quit
        fprintf('3D Slicer closed the link.\n');
        break                             % "break" leaves the while loop
    end

    t1  = tic;
    res = struct('id', req.id, 'ok', true, 'message', '');
    try                                   % a bad request must not stop the server: report the error to Slicer instead
        T      = fus3d_pose(req.az_deg, req.el_deg, req.dist_mm / 1e3);
        target = req.target_mm(:).' / 1e3;                        % mm -> m, as a row
        correct = logical(req.correct);

        % Delays and skull effect for this pose and target (no volume: that comes from E).
        use_ai = correct && isfield(req, 'ai') && logical(req.ai) && ~isempty(A);
        if use_ai
            % The network guesses the skull time shifts; the model then tells us
            % what focus those guesses really give.
            el_head = S.el_local * T(1:3,1:3).' + T(1:3,4).';
            [~, info] = fus3d_simulate(S, T, target, true, volume=false, t_correct=fus3d_ai_predict(A, el_head, target));
        else
            [~, info] = fus3d_simulate(S, T, target, correct, volume=false);
        end
        p = abs(E * single(info.w));                              % the whole field in one matrix product (Pa)

        % Where the grid points are in the head right now: rotate, then shift.
        R = T(1:3, 1:3);   c = T(1:3, 4);
        grid_head = grid_local * R.' + c.';
        p(fus3d_region(S, grid_head) ~= 2) = 0;                   % the model only describes the brain
        [~, i_max] = max(p);
        m = fus3d_metrics(S, [], info, start=grid_head(i_max, :));   % refine the peak, measure the focus

        fid = fopen_retry(raw_file);
        fwrite(fid, p / 1e3, 'single');                           % kPa; x runs fastest (MATLAB's own storage order)
        fclose(fid);

        % ijk_to_ras: voxel index (i,j,k) -> position in the head in mm.
        % Columns 1-3 are one voxel step along each grid axis; column 4 is voxel (0,0,0).
        first_voxel = R * [lx(1); ly(1); lz(1)] + c;
        res.dims               = sz;
        res.ijk_to_ras         = [R * diag(step) * 1e3, first_voxel * 1e3; 0 0 0 1];
        res.transducer_to_head = [R, c * 1e3; 0 0 0 1];
        res.target_mm   = target * 1e3;
        res.correct     = correct;
        res.ai          = use_ai;
        res.focus_mm    = m.focus * 1e3;
        res.peak_kPa    = m.peak / 1e3;
        res.error_mm    = m.error_mm;
        res.lateral_mm  = m.lateral;
        res.axial_mm    = m.axial;
        res.volume_mm3  = m.volume;
        res.isppa_W_cm2 = m.isppa;
        res.mi          = m.mi;
        res.bone_mm     = mean(info.bone) * 1e3;                  % average bone on the 256 rays
        res.delays_us   = info.delays.' * 1e6;                    % firing delays, for colouring the elements
        if fus3d_region(S, target) ~= 2
            res.message = 'The target is outside the brain.';
        elseif correct && isfield(req, 'ai') && logical(req.ai) && isempty(A)
            res.message = 'No trained network found (run matlab/ai_skull_correction.m); using the ray-traced correction.';
        end
    catch err
        res.ok = false;   res.message = err.message;
    end
    res.compute_ms = toc(t1) * 1e3;

    fid = fopen_retry(res_file);                                  % written last: it tells Slicer the answer is complete
    fprintf(fid, '%s', jsonencode(res));
    fclose(fid);
    n_done = n_done + 1;

    if ~opt.quiet && res.ok
        fprintf('%4d  az %4.0f  el %3.0f  dist %3.0f mm  target [%4.0f %4.0f %4.0f] mm  correction %d  ->  %.2f MPa, %.1f mm off target  (%.0f ms)\n', ...
                n_done, req.az_deg, req.el_deg, req.dist_mm, res.target_mm, res.correct, res.peak_kPa/1e3, res.error_mm, res.compute_ms);
    elseif ~res.ok
        fprintf('%4d  could not answer: %s\n', n_done, res.message);
    end
end
fprintf('Link stopped after %d updates.\n', n_done);
end

function data = read_json(file)
% Returns the file's contents as a struct, or [] if the file is missing or
% was caught half-written (the caller simply tries again a moment later).
data = [];
if ~exist(file, 'file'), return; end
try
    data = jsondecode(fileread(file));
catch
    data = [];
end
end

function fid = fopen_retry(file)
% Opens a file for writing. If Slicer happens to be reading it at that
% instant Windows refuses, so wait a few milliseconds and try again.
for attempt = 1:200
    fid = fopen(file, 'w', 'ieee-le');    % 'ieee-le' = little-endian byte order, what Slicer's numpy expects
    if fid > 0, return; end
    pause(0.005);
end
error('Could not open %s for writing.', file);
end
