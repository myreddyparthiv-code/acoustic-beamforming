function [P, info] = fus3d_simulate(S, T, target, correct_skull, opt)
%FUS3D_SIMULATE  3D pressure field of the phased array aimed at TARGET through the skull.
%   [P, info] = fus3d_simulate(S, T, target, correct_skull)
%     S             : struct from fus3d_setup
%     T             : 4x4 transducer pose from fus3d_pose (where the bowl sits and points)
%     target        : [x y z] planned focus (m), head coordinates
%     correct_skull : true -> each element's firing time also undoes the skull's time shift
%   Optional name=value settings:
%     fs_clock = 10e6    round the firing delays to this sample clock (Hz). Default Inf = exact.
%     skull    = false   take the skull away (free-field reference, like a water-tank measurement)
%     volume   = false   skip the 3D volume (P = []) when only info is needed
%
%   P    : pressure amplitude (Pa) on the grid, P(ix,iy,iz), NaN outside the brain
%   info : the beam itself, so other functions can evaluate it anywhere:
%            .el      N x 3 element positions (m)
%            .delays  N x 1 firing delay of each element (s); the farthest element fires first
%            .w       N x 1 complex weight per element = skull loss and total phase (use with fus3d_field)
%            .bone    N x 1 bone thickness crossed by each element's ray (m)
%            .t_skull N x 1 change in travel time caused by the bone (s, negative = arrives early)
%            .amp     N x 1 fraction of each element's pressure that gets through the skull
%
%   This is TRANSMIT delay-and-sum: the same delay = distance/speed idea as the
%   microphone array, but used to make all the waves ARRIVE at one point together.

arguments
    S
    T
    target
    correct_skull
    opt.fs_clock (1,1) double  = Inf
    opt.skull    (1,1) logical = true
    opt.volume   (1,1) logical = true
end
target = target(:).';                                   % make it a 1 x 3 row

% --- element positions in head coordinates: rotate the local layout, then shift it ---
el = S.el_local * T(1:3,1:3).' + T(1:3,4).';            % N x 3
d  = sqrt(sum((el - target).^2, 2));                    % N x 1 distance from each element to the target

% --- what the skull does to each element's wave (straight ray to the target) ---
if opt.skull
    bone = bone_length(S, el, target);                  % N x 1 metres of bone crossed
else
    bone = zeros(S.n_el, 1);
end
% Bone is FASTER than water, so the wave arrives EARLIER: the travel time changes by a negative amount.
t_skull = bone * (1/S.c_skull - 1/S.c_tissue);
% Amplitude: loss at the two bone surfaces, then absorption that grows with thickness (dB -> ratio).
amp = S.T_interface * 10.^(-S.alpha_skull * (bone*100) / 20);
amp(bone == 0) = 1;                                     % rays that miss the bone lose nothing

% --- focusing law: when should each element fire? ---
t_travel = d / S.c_tissue;                              % travel time assuming water all the way
if correct_skull
    t_travel = t_travel + t_skull;                      % use the true travel time through the bone
end
delays = max(t_travel) - t_travel;                      % farthest element fires first (delay 0), nearest last
if isfinite(opt.fs_clock)
    delays = round(delays * opt.fs_clock) / opt.fs_clock;   % hardware can only wait whole clock ticks
end

% --- one complex number per element: amplitude and phase of its wave leaving the skull ---
% Firing late by "delays" and the bone's time shift are both time delays; a
% delay of t seconds at frequency f0 is a phase of -w*t (e^{-j w t}, as in class).
w = amp .* exp(-1j * S.w * (delays + t_skull));

info = struct('el', el, 'delays', delays, 'w', w, 'bone', bone, 't_skull', t_skull, ...
              'amp', amp, 'T', T, 'target', target, 'correct', logical(correct_skull));

% --- add up all elements at every brain grid point ---
% Approximation: every point gets the skull effect of the ray to the TARGET
% (cheap; a full-wave solver such as k-Wave computes the true path to each point).
P = [];
if opt.volume
    P = nan(S.sz);
    P(S.brain_idx) = abs(fus3d_field(S, S.brain_pts, el, w));
end
end

function L = bone_length(S, el, target)
% Metres of bone on the straight line from each element to the target.
% Walk along each ray in small steps (about 0.25 mm) and measure how "deep in
% bone" each sample is: positive inside bone, negative outside. Where the sign
% flips we interpolate, so the length is not rounded to whole steps
% (0.5 mm of bone already shifts the phase by about 28 degrees at 500 kHz).
% A ray may enter and leave bone more than once; every stretch is counted.
ns = 600;
s  = linspace(0, 1, ns)';                               % ns x 1 fractions along the ray
px = el(:,1).' + s .* (target(1) - el(:,1).');          % ns x N sample points
py = el(:,2).' + s .* (target(2) - el(:,2).');
pz = el(:,3).' + s .* (target(3) - el(:,3).');
depth = double(S.bone_frac(px, py, pz)) - 0.5;          % bone fraction minus one half: > 0 inside bone, < 0 outside

a = depth(1:end-1, :);   b = depth(2:end, :);           % the two ends of every step
frac = double(a > 0 & b > 0) ...                        % step completely inside bone
     + (a > 0 & b <= 0) .* a ./ max(a - b, eps) ...     % leaves the bone during this step
     + (a <= 0 & b > 0) .* b ./ max(b - a, eps);        % enters the bone during this step
step = sqrt(sum((el - target).^2, 2)).' / (ns - 1);     % 1 x N step length of each ray
L = (sum(frac, 1) .* step).';                           % N x 1
end
