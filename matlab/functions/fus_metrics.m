function m = fus_metrics(S, P, angle_deg, target)
%FUS_METRICS  The numbers the navigation GUI reports.
%   m.peak     : peak intracranial pressure (relative units)
%   m.focus    : [x y] of the peak (m)
%   m.lateral  : -6 dB focus width ACROSS the beam (mm)
%   m.axial    : -6 dB focus length ALONG the beam (mm)
%   m.error_mm : distance from the planned target to the actual focus (mm)

[m.peak, idx] = max(P(:), [], 'omitnan');
[iy, ix] = ind2sub(size(P), idx);           % turn a single index into (row, col)
m.focus = [S.gx(ix), S.gy(iy)];

% Beam direction points from the transducer toward the head centre
bx = -cosd(angle_deg);  by = -sind(angle_deg);
m.axial   = width6(S, P, m.focus, [bx by], m.peak);
m.lateral = width6(S, P, m.focus, [-by bx], m.peak);
m.error_mm = 1e3 * hypot(m.focus(1) - target(1), m.focus(2) - target(2));
end

function w = width6(S, P, p0, u, peak)
% Walk from the peak along direction u (both ways) until pressure drops below half (-6 dB).
P(isnan(P)) = 0;
s  = (-0.08:0.0002:0.08)';                  % 0.2 mm steps
v  = interp2(S.gx, S.gy, P, p0(1) + s*u(1), p0(2) + s*u(2), 'linear', 0);
mid  = find(s == 0 | abs(s) < 1e-9, 1);
half = peak / 2;
hi = mid;  while hi < numel(s) && v(hi) >= half, hi = hi + 1; end
lo = mid;  while lo > 1        && v(lo) >= half, lo = lo - 1; end
w = (s(hi) - s(lo)) * 1e3;
end
