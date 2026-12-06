%% AI_SKULL_CORRECTION  A neural network learns the skull's time shifts and is used to correct the focus.
% The physics model finds each element's skull time shift by tracing a ray
% through the head model. Here a small neural network is trained to give the
% same 256 numbers directly from the geometry (where the element is, where the
% target is), and then we measure how good a focus its numbers produce.
%
% Steps:
%   1) Make training data: 1500 random transducer positions and targets, 256 rays each.
%   2) Train a small fully-connected network on 1200 of them (5 to 12 minutes on a laptop, no GPU needed).
%   3) Test on 200 set-ups the network has never seen:
%        - how far off is its time shift, in degrees of phase?
%        - focus with its correction, against no correction and against the exact correction
%   4) Save the network (data/skull_net.mat) and figures/ai_skull_correction.png
%
% Be clear about what this is: the network learns OUR model of ONE skull. It
% is a fast stand-in for the ray tracer, not new physics, and it would have
% to be retrained for another head. The same recipe is how published work
% replaces slow full-wave solvers; there the training data come from k-Wave.
%
% Needs the Deep Learning Toolbox. Run from the matlab/ folder.

here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, 'functions'));
figdir = fullfile(here, '..', 'figures');
rng(1);                                      % fixed random seed: the same "random" set-ups on every run

S = fus3d_setup(dx=4e-3);                    % only the head model and the element layout are used

%% 1) Data: random set-ups
n_setups = 1500;
pose = zeros(n_setups, 3);   tgt = zeros(n_setups, 3);
X = cell(n_setups, 1);   Y = cell(n_setups, 1);   % one block of 256 rays per set-up
tic
for i = 1:n_setups
    % transducer anywhere around the upper head; target up to 30 mm from the head centre
    pose(i,:) = [-180 + 360*rand, 15 + 65*rand, 0.135 + 0.025*rand];   % azimuth (deg), elevation (deg), distance (m)
    while true                               % draw targets until one is inside the brain
        t = 0.030 * (2*rand(1, 3) - 1);
        if norm(t) <= 0.030 && fus3d_region(S, t) == 2, break; end
    end
    tgt(i,:) = t;
    T = fus3d_pose(pose(i,1), pose(i,2), pose(i,3));
    [~, info] = fus3d_simulate(S, T, t, true, volume=false);
    X{i} = single(fus3d_ai_features(info.el, t));
    Y{i} = info.t_skull;                     % what the network should learn (seconds)
end
fprintf('1) Simulated %d set-ups (%d rays) in %.0f s\n', n_setups, n_setups*S.n_el, toc);

% Split BY SET-UP, not by ray: all 256 rays of a test set-up are unseen.
i_train = 1:1200;   i_val = 1201:1300;   i_test = 1301:1500;
Xtr = vertcat(X{i_train});   Ytr = vertcat(Y{i_train});
Xva = vertcat(X{i_val});     Yva = vertcat(Y{i_val});
% Networks train best on numbers of size about 1, so scale the times.
A.t_mean  = mean(Ytr);   A.t_scale = std(Ytr);
scale = @(y) single((y - A.t_mean) / A.t_scale);

%% 2) The network: 42 inputs -> 3 hidden layers of 256 -> 1 output
layers = [
    featureInputLayer(size(Xtr, 2), Normalization="none")
    fullyConnectedLayer(256);  reluLayer        % relu(x) = max(x, 0): the bend that lets a network fit curves
    fullyConnectedLayer(256);  reluLayer
    fullyConnectedLayer(256);  reluLayer
    fullyConnectedLayer(1)];
opts = trainingOptions("adam", ...              % adam = the usual step-size rule for training networks
    MaxEpochs=60, MiniBatchSize=2048, ...       % 60 passes over the data, 2048 rays per step
    InitialLearnRate=2e-3, LearnRateSchedule="piecewise", LearnRateDropPeriod=20, LearnRateDropFactor=0.3, ...
    Shuffle="every-epoch", ValidationData={Xva, scale(Yva)}, ValidationFrequency=500, ...
    ExecutionEnvironment="cpu", Plots="none", Verbose=true, VerboseFrequency=500);
tic
A.net = trainnet(Xtr, scale(Ytr), layers, "mse", opts);   % "mse" = mean squared error between guess and truth
fprintf('2) Trained on %d rays in %.0f s\n', size(Xtr, 1), toc);
A.note = 'Skull time-shift network trained by matlab/ai_skull_correction.m on the 3D model (one skull).';
save(fullfile(here, 'data', 'skull_net.mat'), '-struct', 'A');

%% 3) Test on unseen set-ups
n_test = numel(i_test);
err_deg = zeros(S.n_el, n_test);             % phase error of every test ray
frac = zeros(n_test, 3);                     % pressure at the target / exact correction: [none, AI, exact]
miss = zeros(n_test, 2);                     % mm between target and focus: [none, AI]  (first 40 set-ups only)
for j = 1:n_test
    i = i_test(j);
    T = fus3d_pose(pose(i,1), pose(i,2), pose(i,3));
    [~, i_on]  = fus3d_simulate(S, T, tgt(i,:), true,  volume=false);
    [~, i_off] = fus3d_simulate(S, T, tgt(i,:), false, volume=false);
    t_ai = fus3d_ai_predict(A, i_on.el, tgt(i,:));
    [~, i_ai]  = fus3d_simulate(S, T, tgt(i,:), true,  volume=false, t_correct=t_ai);
    % Only DIFFERENCES between elements matter for focusing, so compare after removing the average.
    d = (t_ai - mean(t_ai)) - (i_on.t_skull - mean(i_on.t_skull));
    err_deg(:, j) = 360 * S.f0 * d;
    p = @(info) abs(fus3d_field(S, tgt(i,:), info.el, info.w));
    frac(j, :) = [p(i_off), p(i_ai), p(i_on)] / p(i_on);
    if j <= 40                               % finding the true focus takes longer, so do it for 40 set-ups
        m_off = fus3d_metrics(S, [], i_off);   m_ai = fus3d_metrics(S, [], i_ai);
        miss(j, :) = [m_off.error_mm, m_ai.error_mm];
    end
end
miss = miss(1:min(40, n_test), :);
fprintf('3) Test on %d unseen set-ups (%d rays):\n', n_test, numel(err_deg));
fprintf('   time-shift error of the network: %.1f deg of phase (rms), 95 %% of rays within %.1f deg\n', ...
        rms(err_deg(:)), prctile(abs(err_deg(:)), 95));
fprintf('   skull phase it had to learn:     %.1f deg (rms spread across the elements)\n', ...
        360*S.f0*rms(vertcat(Y{i_test}) - repelem(cellfun(@mean, Y(i_test)), S.n_el)));
fprintf('   pressure at the target, as a fraction of the exact correction (median, worst):\n');
fprintf('      no correction  %.3f  %.3f\n', median(frac(:,1)), min(frac(:,1)));
fprintf('      AI correction  %.3f  %.3f\n', median(frac(:,2)), min(frac(:,2)));
fprintf('   distance from target to focus (median of %d set-ups): none %.2f mm, AI %.2f mm\n', ...
        size(miss, 1), median(miss(:,1)), median(miss(:,2)));
writetable(table(["no correction"; "AI correction"; "exact correction"], median(frac).', min(frac).', ...
           'VariableNames', {'case', 'median_fraction_of_exact', 'worst_fraction_of_exact'}), ...
           fullfile(figdir, 'ai_skull_correction.csv'));

%% 4) Figure
truth = vertcat(Y{i_test});                              % all test rays, ray-traced
guess = double(predict(A.net, vertcat(X{i_test}))) * A.t_scale + A.t_mean;   % the same rays, from the network
blue = [0.12 0.35 0.55];   orange = [0.80 0.33 0.10];   grey = [0.6 0.6 0.6];
fig = figure('Position', [40 40 1400 400]);  theme(fig, 'light');
tl  = tiledlayout(fig, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
ax = nexttile(tl);  hold(ax, 'on');
show = 1:10:numel(truth);                                % every 10th ray keeps the picture light
plot(ax, truth(show)*1e6, guess(show)*1e6, '.', 'Color', blue, 'MarkerSize', 3);
lim = [min(truth) max(truth)]*1e6;
plot(ax, lim, lim, 'k-');
axis(ax, 'square');  grid(ax, 'on');  xlabel(ax, 'Skull time shift from ray tracing (\mus)');  ylabel(ax, 'Neural network (\mus)');
title(ax, 'A  Network against the model (unseen set-ups)');  ax.TitleHorizontalAlignment = 'left';
ax = nexttile(tl);
histogram(ax, err_deg(:), -90:5:90, 'FaceColor', blue, 'EdgeColor', 'none', 'Normalization', 'probability');
grid(ax, 'on');  xlabel(ax, 'Phase error of the network (deg)');  ylabel(ax, 'Share of rays');
title(ax, sprintf('B  Error per ray: %.0f deg rms', rms(err_deg(:))));  ax.TitleHorizontalAlignment = 'left';
ax = nexttile(tl);  hold(ax, 'on');
[~, order] = sort(frac(:, 1));
plot(ax, 1:n_test, frac(order, 1), '.', 'Color', orange, 'MarkerSize', 9, 'DisplayName', 'no correction');
plot(ax, 1:n_test, frac(order, 2), '.', 'Color', blue,   'MarkerSize', 9, 'DisplayName', 'AI correction');
yline(ax, 1, '-', 'Color', grey, 'DisplayName', 'exact correction');
ylim(ax, [0 1.1]);  grid(ax, 'on');  xlabel(ax, 'Test set-up (sorted)');  ylabel(ax, 'Pressure at target / exact correction');
title(ax, 'C  What the correction buys');  ax.TitleHorizontalAlignment = 'left';
legend(ax, 'Location', 'southeast', 'FontSize', 8);
exportgraphics(fig, fullfile(figdir, 'ai_skull_correction.png'), 'Resolution', 200);
fprintf('4) Saved data/skull_net.mat, figures/ai_skull_correction.png and .csv\n');
