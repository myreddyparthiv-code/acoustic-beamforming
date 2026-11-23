function [P, ex, ey] = fus_simulate(S, angle_deg, dist, target, correct_skull)
%FUS_SIMULATE  Pressure field from a focused linear array aimed at TARGET.
%   [P, ex, ey] = fus_simulate(S, angle_deg, dist, target, correct_skull)
%     angle_deg     : where around the head the transducer sits (deg)
%     dist          : distance from head centre to the array (m)
%     target        : [x y] focus point (m)
%     correct_skull : true -> pre-compensate the skull's phase error
%   P = pressure amplitude on the grid (NaN outside the brain); ex, ey = element positions.
%
%   This is TRANSMIT beamforming: same delay = distance/speed idea as the
%   microphones, but used to make all waves ARRIVE at one point together.

% --- element positions: a straight array facing the head centre ---
cx = dist*cosd(angle_deg);   cy = dist*sind(angle_deg);    % array centre
ux = -sind(angle_deg);       uy = cosd(angle_deg);         % direction along the array
offs = ((0:S.n_el-1) - (S.n_el-1)/2) * S.pitch;            % 1 x N offsets
ex = cx + offs*ux;   ey = cy + offs*uy;                    % 1 x N

% --- skull path length from each element to the target (straight ray) ---
s  = linspace(0, 1, 80)';                   % 80 sample points along each ray
rx = ex + s .* (target(1) - ex);            % 80 x N  (implicit expansion)
ry = ey + s .* (target(2) - ey);
r  = hypot(rx, ry);
in_skull = (r < S.R_head) & (r > S.skull_inner(atan2(ry, rx)));
seg = hypot(target(1) - ex, target(2) - ey) / (numel(s) - 1);
L   = sum(in_skull, 1) .* seg;              % 1 x N, metres of bone crossed

% Extra phase from travelling through faster bone (the "aberration")
w = 2*pi*S.f0;
skull_phase = w * L * (1/S.c_skull - 1/S.c_tissue);
amp = 10.^(-S.atten_db * (L > 0) / 20);

% --- focusing phase: element i fires so its wave arrives in step at the target ---
phase = S.k * hypot(target(1) - ex, target(2) - ey);
if correct_skull
    phase = phase - skull_phase;            % undo the skull's phase error
end

% --- add up all elements at every grid point ---
% X(:) is a column of all grid points (G x 1); ex is 1 x N  ->  r_grid is G x N
r_grid = hypot(S.X(:) - ex, S.Y(:) - ey) + 1e-6;
% Approximation: every grid point gets the skull phase of the ray to the TARGET
% (cheap; a real solver such as k-Wave computes the true path to each point)
p = sum(amp .* exp(1j*(phase - S.k*r_grid + skull_phase)) ./ sqrt(r_grid), 2);

P = reshape(abs(p) / S.n_el, size(S.X));
P(~S.inside_brain) = NaN;                   % only report pressure inside the brain
end
