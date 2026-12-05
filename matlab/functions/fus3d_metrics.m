function m = fus3d_metrics(S, P, info, opt)
%FUS3D_METRICS  The numbers the navigation display reports (3D version of fus_metrics).
%   m = fus3d_metrics(S, P, info)      P and info come from fus3d_simulate
%   m = fus3d_metrics(S, [], info, start=[x y z])   begin the peak search at this point (m)
%   m.peak      peak intracranial pressure (Pa)
%   m.focus     [x y z] of the peak (m), refined between grid points
%   m.error_mm  distance from the planned target to the actual focus (mm)
%   m.axial     -6 dB focus length ALONG the beam (mm)
%   m.lateral   -6 dB focus widths ACROSS the beam, two perpendicular directions (mm)
%   m.volume    -6 dB focal volume (mm^3), treating the focus as an ellipsoid
%   m.isppa     intensity at the peak (W/cm^2) = p^2 / (2*rho*c)
%   m.mi        mechanical index = peak pressure in MPa / sqrt(frequency in MHz)
%   m.s_axial, m.prof_axial   pressure (Pa) along the beam through the focus, for plotting
%   m.s_lat,   m.prof_lat     the same across the beam (two columns, one per direction)
%   P may be [] : the search then starts from the planned target instead of the grid peak.

arguments
    S
    P
    info
    opt.start (1,3) double = [NaN NaN NaN]        % NaN means "not given": decide from P as described above
end

% --- 1) coarse peak: the largest grid value inside the brain ---
if ~any(isnan(opt.start))
    start = opt.start;                            % the caller already knows roughly where the peak is
elseif isempty(P)
    start = info.target;
else
    [~, idx] = max(P(:), [], 'omitnan');
    [ix, iy, iz] = ind2sub(S.sz, idx);            % turn one index into (ix, iy, iz)
    start = [S.gx(ix), S.gy(iy), S.gz(iz)];
end

% --- 2) refine between grid points ---
% The beam is a formula, not just a grid, so we can ask for the pressure at
% ANY point. fminsearch moves a point around until the pressure stops rising
% (it minimises, so we hand it the negative pressure).
amp_at = @(q) abs(fus3d_field(S, q, info.el, info.w));
opts   = optimset('TolX', 2e-5, 'TolFun', 1, 'MaxFunEvals', 600, 'Display', 'off');
focus  = fminsearch(@(q) -amp_at(q), start, opts);
if fus3d_region(S, focus) ~= 2 || amp_at(focus) < amp_at(start)
    focus = start;                                % keep the grid peak if the search left the brain
end
m.focus    = focus;
m.peak     = amp_at(focus);
m.error_mm = 1e3 * norm(focus - info.target);

% --- 3) beam directions: along the beam, and two directions across it ---
apex = info.T(1:3,4).';
u  = (focus - apex) / norm(focus - apex);         % along the beam: from the bowl's apex to the focus
v1 = info.T(1:3,1).';                             % transducer's own x axis ...
v1 = v1 - (v1*u.')*u;   v1 = v1 / norm(v1);       % ... made exactly perpendicular to the beam
v2 = cross(u, v1);                                % and the third direction
m.axis = u;   m.lat_dirs = [v1; v2];

% --- 4) pressure along the three lines through the focus (0.1 mm steps) ---
% The focus is long and thin, so the line along the beam is longer (+/-40 mm)
% than the two across it (+/-15 mm). Shorter lines = fewer points = faster.
sa = (-0.040:0.0001:0.040)';
sl = (-0.015:0.0001:0.015)';
m.s_axial    = sa;
m.s_lat      = sl;
m.prof_axial = line_profile(S, info, focus, u,  sa);
m.prof_lat   = [line_profile(S, info, focus, v1, sl), line_profile(S, info, focus, v2, sl)];
m.axial      = width6(sa, m.prof_axial, m.peak);
m.lateral    = [width6(sl, m.prof_lat(:,1), m.peak), width6(sl, m.prof_lat(:,2), m.peak)];
m.volume     = pi/6 * m.axial * m.lateral(1) * m.lateral(2);   % ellipsoid with these three diameters

% --- 5) safety numbers used in the focused-ultrasound literature ---
m.isppa = m.peak^2 / (2*S.rho_tissue*S.c_tissue) / 1e4;        % W/m^2 -> W/cm^2
m.mi    = (m.peak/1e6) / sqrt(S.f0/1e6);
end

function a = line_profile(S, info, p0, dir, s)
% Pressure amplitude at p0 + s*dir, set to zero outside the brain.
pts = p0 + s .* dir;
a   = abs(fus3d_field(S, pts, info.el, info.w));
a(fus3d_region(S, pts) ~= 2) = 0;
end

function w = width6(s, a, peak)
% Full width (mm) of the part around s = 0 where the pressure stays above half the peak (-6 dB).
half = peak/2;
mid  = find(abs(s) < 1e-9, 1);
hi = mid;  while hi < numel(s) && a(hi+1) >= half, hi = hi + 1; end
lo = mid;  while lo > 1        && a(lo-1) >= half, lo = lo - 1; end
% hi and lo are the last samples still above half; interpolate to the exact crossing.
s_hi = s(hi);   if hi < numel(s), s_hi = s(hi) + (s(hi+1)-s(hi)) * (a(hi)-half)/(a(hi)-a(hi+1)); end
s_lo = s(lo);   if lo > 1,        s_lo = s(lo) - (s(lo)-s(lo-1)) * (a(lo)-half)/(a(lo)-a(lo-1)); end
w = (s_hi - s_lo) * 1e3;
end
