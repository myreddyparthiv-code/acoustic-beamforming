function p = fus3d_field(S, pts, el, w, gf)
%FUS3D_FIELD  Complex pressure (Pa) at any points, added up over all elements.
%   p = fus3d_field(S, pts, el, w)
%     pts : G x 3 points (m),  el : N x 3 element positions (m),  w : N x 1 complex weights
%   abs(p) is the pressure amplitude, angle(p) its phase.
%   Usually called as  fus3d_field(S, pts, info.el, info.w)  with info from fus3d_simulate.
%   Optional 5th input gf: the point all elements face (see fus3d_propagator).
%   Left out, it is worked out from the element positions.
%
%   Same maths as fus3d_propagator (p = E * w), but done a few elements at a
%   time so the G x N matrix never has to fit in memory all at once.

G = size(pts, 1);   N = size(el, 1);
if nargin < 5                                    % centre of the sphere the elements lie on (see fus3d_propagator)
    sol = [2*el, ones(N, 1)] \ sum(el.^2, 2);
    gf  = sol(1:3).';
end
p = zeros(G, 1);
B = max(1, floor(4e6 / G));              % elements per block: each block matrix stays near 64 MB
for i = 1:B:N
    j = i:min(i+B-1, N);                 % this block's elements
    p = p + fus3d_propagator(S, pts, el(j,:), gf) * w(j);
end
end
