function T = fus3d_pose(az_deg, el_deg, dist)
%FUS3D_POSE  Where the transducer sits: a 4x4 matrix from transducer to head coordinates.
%   T = fus3d_pose(az_deg, el_deg, dist)
%     az_deg : angle around the head in the x-y plane (0 = +x, 90 = +y)
%     el_deg : angle up from the x-y plane (90 = straight above the head)
%     dist   : distance from the head centre to the bowl's apex (m)
%   The bowl always faces the head centre, like the 2D model's array.
%
%   T is a "homogeneous transform", the same kind of matrix 3D Slicer uses:
%   head_point = T(1:3,1:3) * transducer_point + T(1:3,4).
%   Its columns are the transducer's x, y, z axes and its position, written in head coordinates.

c  = dist * [cosd(el_deg)*cosd(az_deg); cosd(el_deg)*sind(az_deg); sind(el_deg)];   % apex position
zc = -c / norm(c);                       % beam axis: from the apex toward the head centre
up = [0; 0; 1];
if abs(zc(3)) > 0.99, up = [1; 0; 0]; end    % straight above/below: "up" would be parallel to the beam
xc = cross(up, zc);   xc = xc / norm(xc);    % any direction perpendicular to the beam
yc = cross(zc, xc);                          % completes a right-handed set of axes
T  = [xc, yc, zc, c; 0 0 0 1];
end
