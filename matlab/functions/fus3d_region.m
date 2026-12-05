function region = fus3d_region(S, pts)
%FUS3D_REGION  Which material each point is in: 0 = water outside the head, 1 = skull bone, 2 = brain.
%   region = fus3d_region(S, pts)     pts : G x 3 points (m), head coordinates
r    = sqrt(sum(pts.^2, 2));                       % distance from the head centre
n    = pts ./ max(r, eps);                         % unit direction (eps avoids 0/0 at the centre itself)
r_in = S.skull_inner(n(:,1), n(:,2), n(:,3));      % inner skull radius in that direction
region = zeros(size(r));
region(r <= S.R_head & r >= r_in) = 1;
region(r < r_in) = 2;
end
