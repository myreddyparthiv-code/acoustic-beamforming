function p = fus3d_field(S, pts, el, w)
%FUS3D_FIELD  Complex pressure (Pa) at any points, added up over all elements.
%   p = fus3d_field(S, pts, el, w)
%     pts : G x 3 points (m),  el : N x 3 element positions (m),  w : N x 1 complex weights
%   abs(p) is the pressure amplitude, angle(p) its phase.
%   Usually called as  fus3d_field(S, pts, info.el, info.w)  with info from fus3d_simulate.
%
%   Same maths as fus3d_propagator (p = E * w), but done a few elements at a
%   time so the G x N matrix never has to fit in memory all at once.

G = size(pts, 1);   N = size(el, 1);
p = zeros(G, 1);
B = max(1, floor(4e6 / G));              % elements per block: each block matrix stays near 64 MB
for i = 1:B:N
    j = i:min(i+B-1, N);                 % this block's elements
    p = p + fus3d_propagator(S, pts, el(j,:)) * w(j);
end
end
