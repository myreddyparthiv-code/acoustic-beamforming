function E = fus3d_propagator(S, pts, el, gf)
%FUS3D_PROPAGATOR  E(g,n) = pressure at point g from element n driven with weight 1.
%   E = fus3d_propagator(S, pts, el)       pts : G x 3 points (m),  el : N x 3 elements (m)
%   E = fus3d_propagator(S, pts, el, gf)   gf  : [x y z] the point all elements face (the bowl's
%                                                geometric focus). Needed when el has fewer than
%                                                4 elements; otherwise it is worked out from el.
%
%   Each element is a small flat disc (radius S.el_radius) facing the bowl's
%   geometric focus. Its wave reaches a point at distance r with a phase lag
%   of k*r (travel time), 1/r weaker (spherical spreading), and weaker again
%   the further the point lies off the element's own axis:
%       E = scale * D(theta) * exp(-j*k*r) / r
%       D(theta) = 2*J1(x)/x,   x = k * radius * sin(theta)      (a "piston" source)
%   D is 1 straight ahead and falls off to the side. A point source (the
%   earlier version of this model) would have D = 1 everywhere, which makes
%   steering far off axis look easier than it is. S.el_radius = 0 gives that back.
%
%   The field is LINEAR in the element weights (superposition), so for any
%   weights w the total field is the matrix product  p = E * w.
%   That is why the live display can precompute E once and stay fast.

% Column minus row gives a G x N matrix (implicit expansion): r(g,n) = distance from element n to point g.
dx = pts(:,1) - el(:,1).';   dy = pts(:,2) - el(:,2).';   dz = pts(:,3) - el(:,3).';
r  = sqrt(dx.^2 + dy.^2 + dz.^2);
E  = S.scale * exp(-1j*S.k*r) ./ r;
if S.el_radius == 0, return; end                   % point sources: nothing more to do

% --- which way does each element face? Toward the centre of the sphere the elements lie on. ---
if nargin < 4                                      % nargin = how many inputs the caller gave
    if size(el, 1) < 4, error('fus3d_propagator: give the geometric focus gf when el has fewer than 4 elements.'); end
    % Every element satisfies |e - c|^2 = R^2, i.e. 2*e*c' + (R^2 - |c|^2) = |e|^2:
    % a set of straight-line equations in the unknown centre c, solved by "\".
    sol = [2*el, ones(size(el,1), 1)] \ sum(el.^2, 2);
    gf  = sol(1:3).';
end
n = gf - el;   n = n ./ sqrt(sum(n.^2, 2));        % N x 3 unit vectors: each element's own axis

% --- angle between that axis and the direction to each point ---
cos_t = (dx.*n(:,1).' + dy.*n(:,2).' + dz.*n(:,3).') ./ r;
sin_t = sqrt(max(1 - cos_t.^2, 0));
% D(sin_t) is read from a table of 4097 values instead of calling besselj
% hundreds of millions of times (the table is exact to about 1e-7).
persistent tab tab_ka                              % "persistent" variables keep their value between calls
ka = S.k * S.el_radius;
if isempty(tab) || tab_ka ~= ka
    x = ka * linspace(0, 1, 4097);
    tab = 2*besselj(1, x) ./ x;   tab(1) = 1;      % besselj(1, x) is the Bessel function J1; the limit at x = 0 is 1
    tab_ka = ka;
end
pos = sin_t * 4096 + 1;                            % position in the table, as a decimal number
i0  = min(floor(pos), 4096);   f = pos - i0;       % the entry below it, and how far toward the next one
% reshape(...) keeps the G x N shape: indexing a row vector with a column would return a row
D   = reshape(tab(i0), size(i0)) .* (1 - f) + reshape(tab(i0 + 1), size(i0)) .* f;   % straight-line interpolation between the two entries
D(cos_t <= 0) = 0;                                 % nothing is radiated backwards
E = E .* D;
end
