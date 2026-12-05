function E = fus3d_propagator(S, pts, el)
%FUS3D_PROPAGATOR  E(g,n) = pressure at point g from element n driven with weight 1.
%   E = fus3d_propagator(S, pts, el)     pts : G x 3 points (m),  el : N x 3 elements (m)
%
%   Each element is a point source. Its wave reaches a point at distance r
%   with a phase lag of k*r (travel time) and 1/r weaker (spherical spreading):
%       E = scale * exp(-j*k*r) / r
%   The field is LINEAR in the element weights (superposition), so for any
%   weights w the total field is the matrix product  p = E * w.
%   That is why the live display can precompute E once and stay fast.

% Column minus row gives a G x N matrix (implicit expansion): r(g,n) = distance from element n to point g.
r = sqrt((pts(:,1) - el(:,1).').^2 + (pts(:,2) - el(:,2).').^2 + (pts(:,3) - el(:,3).').^2);
E = S.scale * exp(-1j*S.k*r) ./ r;
end
