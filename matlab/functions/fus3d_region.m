function region = fus3d_region(S, pts)
%FUS3D_REGION  Which material each point is in: 0 = water outside the head, 1 = skull bone, 2 = brain.
%   region = fus3d_region(S, pts)     pts : G x 3 points (m), head coordinates
%
%   Looks the point up in the 1 mm head model: find the cube the point falls
%   in and read that cube's label. Points outside the stored box are water.
ijk = round((pts - S.head_first) / S.head_dx) + 1;   % which cube: (ix, iy, iz), counting from 1
sz  = size(S.head_label);
inside = all(ijk >= 1 & ijk <= sz, 2);               % true for points that are inside the stored box
region = zeros(size(pts, 1), 1);
% sub2ind turns (ix, iy, iz) into the single position MATLAB uses inside a 3D array
region(inside) = S.head_label(sub2ind(sz, ijk(inside,1), ijk(inside,2), ijk(inside,3)));
end
