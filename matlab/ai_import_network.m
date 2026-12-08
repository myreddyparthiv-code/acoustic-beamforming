function A = ai_import_network(run_name)
%AI_IMPORT_NETWORK  Brings a network trained in Python (ai/train.py) into MATLAB and tests it.
%   ai_import_network("baseline")     reads  ai/runs/baseline/model.json
%                                     writes matlab/data/skull_net_baseline.mat
%
% Python scores a network with a shortcut (it adds up 256 arrows). Here the
% same network is put through the full 3D model on 40 of the test set-ups, so
% the two numbers can be compared. Then try it in 3D Slicer:
%   fus3d_slicer_link(net_file="data/skull_net_baseline.mat")   and tick "AI correction".
arguments
    run_name (1,1) string
end
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, 'functions'));
J = jsondecode(fileread(fullfile(here, '..', 'ai', 'runs', run_name, 'model.json')));

% jsondecode gives the layers as a struct array or a cell array, depending on
% whether their sizes match. Put them in cell arrays either way.
A = struct('arch', string(J.arch), 'act', string(J.act), 'freqs', J.freqs(:).', ...
           't_mean', J.t_mean_s, 't_scale', J.t_scale_s, 'note', J.note);
n = numel(J.hidden);   A.W = cell(1, n);   A.b = cell(1, n);
for k = 1:n
    if iscell(J.hidden), L = J.hidden{k}; else, L = J.hidden(k); end
    A.W{k} = L.W;   A.b{k} = L.b(:);
end
A.W_out = J.out.W(:).';   A.b_out = J.out.b;
out_file = fullfile(here, 'data', "skull_net_" + run_name + ".mat");
save(out_file, '-struct', 'A');

% Test with the full model on set-ups 1301..1340 (MATLAB numbering), which
% training never saw. Same random draws as ai_export_dataset.m, so the same set-ups.
S = fus3d_setup(dx=4e-3);
rng(1);
frac = zeros(40, 2);                             % pressure at target / exact correction: [none, network]
for i = 1:1340
    pose = [-180 + 360*rand, 15 + 65*rand, 0.135 + 0.025*rand];
    while true
        t = 0.030 * (2*rand(1, 3) - 1);
        if norm(t) <= 0.030 && fus3d_region(S, t) == 2, break; end
    end
    if i <= 1300, continue; end                  % only draw the numbers for the earlier set-ups, do not simulate them
    T = fus3d_pose(pose(1), pose(2), pose(3));
    [~, exact] = fus3d_simulate(S, T, t, true,  volume=false);
    [~, none]  = fus3d_simulate(S, T, t, false, volume=false);
    [~, ai]    = fus3d_simulate(S, T, t, true,  volume=false, t_correct=fus3d_ai_predict(A, exact.el, t));
    p = @(info) abs(fus3d_field(S, t, info.el, info.w));
    frac(i - 1300, :) = [p(none), p(ai)] / p(exact);
end
fprintf('Network "%s" in the full 3D model, 40 unseen set-ups:\n', run_name);
fprintf('  pressure at the target / exact correction: network median %.3f, worst %.3f   (no correction: median %.3f)\n', ...
        median(frac(:, 2)), min(frac(:, 2)), median(frac(:, 1)));
fprintf('Saved %s\n', out_file);
end
