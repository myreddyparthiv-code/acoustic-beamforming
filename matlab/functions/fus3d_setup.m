function S = fus3d_setup(opt)
%FUS3D_SETUP  Constants, head model (real skull shape), transducer and grid for the 3D focused-ultrasound model.
%   S = fus3d_setup()                  default: 256-element spiral array, 1 mm grid
%   S = fus3d_setup(dx=2e-3)           coarser 2 mm grid (8x fewer points, much faster)
%   S = fus3d_setup(layout="grid")     elements on a regular grid (used to show grating lobes)
%   S = fus3d_setup(n_el=128)          fewer elements
%
%   Coordinates: metres, origin in the middle of the brain cavity. In 3D Slicer
%   the same axes are x = Right, y = Anterior, z = Superior (Slicer calls this "RAS").
%
%   Simplified model (state this in the report):
%     - water and brain: uniform, c = 1500 m/s, no absorption
%     - skull: the real skull shape of the transcranial-ultrasound benchmark
%       (see matlab/build_head_model.m for the source), filled with ONE
%       homogeneous bone material. The shape is real; the inside of the bone
%       (dense outer layers, spongy middle) is not modelled.
%     - each element = small disc (piston), p ~ D(theta) exp(-j k r)/r
%     - skull effect = one complex factor per element ("phase screen"): where
%       the element's ray enters the bone, the skull is treated as a flat bone
%       plate between water and brain, hit at the ray's angle. The plate
%       formula includes refraction, the echoes inside the bone, absorption
%       and the critical angle. Shear waves in the bone are ignored, and the
%       ray itself is still drawn straight.
%   Bone values are the cortical-bone numbers of the transcranial benchmark by
%   Aubry et al., J. Acoust. Soc. Am. 152, 1003 (2022): 2800 m/s, 1850 kg/m^3,
%   4 dB/cm at 500 kHz.

% An "arguments" block lets callers write name=value options and fills in the
% defaults listed here when an option is left out.
arguments
    opt.dx     (1,1) double = 1e-3       % grid spacing (m)
    opt.n_el   (1,1) double = 256        % number of transducer elements
    opt.layout (1,1) string = "spiral"   % "spiral" or "grid"
end

%% Acoustics
S.f0         = 500e3;                 % 500 kHz: low enough to get through skull
S.w          = 2*pi*S.f0;             % angular frequency (rad/s)
S.c_tissue   = 1500;                  % m/s, water and brain
S.c_skull    = 2800;                  % m/s, bone is faster
S.rho_tissue = 1000;                  % kg/m^3
S.rho_skull  = 1850;                  % kg/m^3
S.alpha_skull = 4;                    % absorption in bone, dB per cm at 500 kHz
S.alpha_np    = S.alpha_skull * 100 / (20*log10(exp(1)));   % the same in nepers per metre (1 Np = 8.686 dB)
S.k          = S.w / S.c_tissue;      % wavenumber in water (rad/m)
S.lambda     = S.c_tissue / S.f0;     % 3 mm wavelength

% Fraction of the pressure that gets through the two bone surfaces (water->bone,
% bone->brain) at normal incidence: 4*Z1*Z2/(Z1+Z2)^2 with Z = density * speed.
Z1 = S.rho_tissue*S.c_tissue;   Z2 = S.rho_skull*S.c_skull;
S.T_interface = 4*Z1*Z2 / (Z1 + Z2)^2;      % about 0.70 (-3.1 dB)

%% Head: a real skull on a 1 mm grid (built once by matlab/build_head_model.m)
% The file holds, for every 1 mm cube, the fraction that is bone and the
% fraction that lies in the brain cavity (0..255 = 0..100 %).
model_file = fullfile(fileparts(mfilename('fullpath')), '..', 'data', 'head_model.mat');
if ~exist(model_file, 'file')
    error('matlab/data/head_model.mat is missing. Run matlab/build_head_model.m once to create it.');
end
H = load(model_file);
hx = H.gx_mm * 1e-3;   hy = H.gy_mm * 1e-3;   hz = H.gz_mm * 1e-3;     % cube centres (m)
bone  = single(H.bone_u8)  / 255;     % "single" numbers take half the memory of MATLAB's usual "double"
brain = single(H.brain_u8) / 255;
S.head_source = H.source;
% S.bone_frac(x, y, z) gives the bone fraction at ANY point, not only at cube
% centres: a griddedInterpolant blends the eight cubes around the point. The
% bone surface is where this value passes 0.5, which is much smoother than the
% 1 mm stair steps of a yes/no grid. 'nearest' = outside the grid, use the edge value (water).
S.bone_frac = griddedInterpolant({hx, hy, hz}, bone, 'linear', 'nearest');
% A yes/no label per cube for quick look-ups: 0 = water, 1 = bone, 2 = brain (see fus3d_region).
S.head_label = zeros(size(bone), 'uint8');
S.head_label(brain >= 0.5) = 2;
S.head_label(bone  >= 0.5) = 1;
S.head_first = [hx(1), hy(1), hz(1)];  % centre of cube (1,1,1) in metres
S.head_dx    = 1e-3;                   % cube size of the stored head (m)

%% Default set-up used by the demo scripts (change it here and they all follow)
S.pose0   = [20 35 0.145];            % transducer azimuth (deg), elevation (deg), distance from the head centre (m)
S.target0 = [0.010 0.010 0.015];      % planned focus [x y z] (m)

%% Transducer: elements on a spherical cap ("bowl"), all facing its centre of curvature
% Sized for an adult head: the skull is up to 98 mm from the head centre, so
% the bowl sits about 145 mm out and has to focus that far.
S.roc      = 0.150;                   % radius of curvature = distance to the geometric focus (m)
S.aperture = 0.180;                   % diameter of the bowl opening (m)
a      = S.aperture/2;
th_max = asin(a / S.roc);             % half-angle of the cap seen from the geometric focus
switch opt.layout
    case "spiral"
        % Sunflower (Fibonacci) spiral: every element covers the same area and
        % the pattern never repeats, so there is no regular spacing that could
        % make grating lobes (the 3D answer to the d <= lambda/2 rule).
        i   = (0:opt.n_el-1)';
        cth = 1 - (i + 0.5)/opt.n_el * (1 - cos(th_max));   % cos(angle from the axis), evenly spaced = equal areas
        th  = acos(cth);
        ph  = i * pi*(3 - sqrt(5));                         % turn by the golden angle each step
    case "grid"
        % Regular square grid with about the same number of elements.
        pitch = sqrt(pi*a^2 / opt.n_el);
        m = ceil(a / pitch);
        g = ((-m:m-1) + 0.5) * pitch;                       % symmetric about the bowl's axis
        [gx, gy] = meshgrid(g);
        keep = hypot(gx, gy) <= a;
        th = asin(hypot(gx(keep), gy(keep)) / S.roc);
        ph = atan2(gy(keep), gx(keep));
    otherwise
        error('layout must be "spiral" or "grid"');
end
% Element positions in the TRANSDUCER's own frame: the bowl's lowest point
% (apex) is the origin and the beam leaves along +z, so the geometric focus
% is at [0 0 roc]. fus3d_pose says where this frame sits around the head.
S.el_local = S.roc * [sin(th).*cos(ph), sin(th).*sin(ph), 1 - cos(th)];   % N x 3
S.n_el     = size(S.el_local, 1);
S.layout   = opt.layout;
S.el_pitch = sqrt(2*pi*S.roc^2*(1 - cos(th_max)) / S.n_el);   % typical spacing = sqrt(cap area / N)
S.el_radius = 0.004;                  % each element is a disc of this radius (m); 0 = ideal point source

%% Pressure units
% Real transducers are calibrated in a water tank. We do the same: the sum over
% elements is scaled so that, with NO skull, the pressure at the geometric
% focus is p_free. Everything else is then in pascals relative to that.
S.p_free = 1.0e6;                     % 1 MPa free-field focal pressure
S.scale  = S.p_free / (S.n_el / S.roc);

%% Grid: a box around the head, indexed P(ix, iy, iz)
% The pressure is computed on every "step"-th cube of the head grid: step = 1
% for dx = 1 mm, 2 for 2 mm, and so on. The picks are lined up so that the
% head centre (0,0,0) is always one of the grid points.
step = round(opt.dx / S.head_dx);
if step < 1 || abs(step*S.head_dx - opt.dx) > 1e-9
    error('dx must be a whole number of millimetres (1e-3, 2e-3, ...).');
end
pick = @(g) [fliplr(find(abs(g) < 1e-9) : -step : 1), find(abs(g) < 1e-9) + step : step : numel(g)];
kx = pick(hx);   ky = pick(hy);   kz = pick(hz);     % which cubes of the head grid are used
S.dx = opt.dx;
S.gx = hx(kx);   S.gy = hy(ky);   S.gz = hz(kz);
% ndgrid (not meshgrid) keeps x as the FIRST index, which is the order 3D Slicer expects.
[X, Y, Z] = ndgrid(S.gx, S.gy, S.gz);
region    = S.head_label(kx, ky, kz);
S.sz      = size(X);
S.brain   = region == 2;              % true where a grid point is inside the brain
S.skull   = region == 1;              % true where a grid point is bone
S.bone_grid  = bone(kx, ky, kz);      % bone fraction on this grid (for drawing smooth outlines)
S.brain_grid = brain(kx, ky, kz);     % brain-cavity fraction on this grid
S.brain_idx = find(S.brain);          % positions of the brain points inside the volume
S.brain_pts = [X(S.brain_idx), Y(S.brain_idx), Z(S.brain_idx)];   % G x 3 list of brain points
end
