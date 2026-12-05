function S = fus3d_setup(opt)
%FUS3D_SETUP  Constants, head phantom, transducer and grid for the 3D focused-ultrasound model.
%   S = fus3d_setup()                  default: 256-element spiral array, 1 mm grid
%   S = fus3d_setup(dx=2e-3)           coarser 2 mm grid (8x fewer points, much faster)
%   S = fus3d_setup(layout="grid")     elements on a regular grid (used to show grating lobes)
%   S = fus3d_setup(n_el=128)          fewer elements
%
%   Coordinates: metres, origin at the head centre. In 3D Slicer the same axes
%   are x = Right, y = Anterior, z = Superior (Slicer calls this "RAS").
%
%   Simplified model (state this in the report):
%     - water and brain: uniform, c = 1500 m/s, no absorption
%     - skull: ONE homogeneous bone layer between a sphere (outside) and a wavy
%       inner surface, so the bone thickness changes around the head (2-10 mm)
%     - each element = point source, p ~ exp(-j k r)/r  (3D spreading; the 2D
%       model in fus_setup used 1/sqrt(r))
%     - skull effect = per-element time shift + amplitude loss along a straight
%       ray ("phase screen"). Refraction, reverberation and shear waves are ignored.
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
S.k          = S.w / S.c_tissue;      % wavenumber in water (rad/m)
S.lambda     = S.c_tissue / S.f0;     % 3 mm wavelength

% Fraction of the pressure that gets through the two bone surfaces (water->bone,
% bone->brain) at normal incidence: 4*Z1*Z2/(Z1+Z2)^2 with Z = density * speed.
Z1 = S.rho_tissue*S.c_tissue;   Z2 = S.rho_skull*S.c_skull;
S.T_interface = 4*Z1*Z2 / (Z1 + Z2)^2;      % about 0.70 (-3.1 dB)

%% Head phantom (same sizes as the 2D model: its slice z = 0 is the 2D head)
S.R_head      = 0.070;                % outer skull radius (m)
S.skull_t     = 0.006;                % mean bone thickness (m)
S.skull_var   = 0.004;                % thickness changes +/- 4 mm around the head
S.skull_var_z = 0.001;                % extra +/- 1 mm change from bottom to top
% Inner skull radius for a unit direction (nx,ny,nz) from the head centre.
% 3*nx^2*ny - ny^3 equals sin(3*azimuth)*cos(elevation)^3, so in the plane
% z = 0 this is exactly the 2D model's  R_head - (t + var*sin(3*theta)).
% Writing it with nx,ny,nz (not angles) keeps it smooth at the poles.
S.skull_inner = @(nx, ny, nz) S.R_head - (S.skull_t ...
                  + S.skull_var   * (3*nx.^2.*ny - ny.^3) ...
                  + S.skull_var_z * (2*nx.*nz));

%% Transducer: elements on a spherical cap ("bowl"), all facing its centre of curvature
S.roc      = 0.100;                   % radius of curvature = distance to the geometric focus (m)
S.aperture = 0.120;                   % diameter of the bowl opening (m)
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

%% Pressure units
% Real transducers are calibrated in a water tank. We do the same: the sum over
% elements is scaled so that, with NO skull, the pressure at the geometric
% focus is p_free. Everything else is then in pascals relative to that.
S.p_free = 1.0e6;                     % 1 MPa free-field focal pressure
S.scale  = S.p_free / (S.n_el / S.roc);

%% Grid: a cube around the head, indexed P(ix, iy, iz)
n = round(0.080 / opt.dx);
S.dx = opt.dx;
S.gx = (-n:n) * opt.dx;   S.gy = S.gx;   S.gz = S.gx;
% ndgrid (not meshgrid) keeps x as the FIRST index, which is the order 3D Slicer expects.
[X, Y, Z] = ndgrid(S.gx, S.gy, S.gz);
region    = reshape(fus3d_region(S, [X(:) Y(:) Z(:)]), size(X));
S.sz      = size(X);
S.brain   = region == 2;              % true where a grid point is inside the brain
S.skull   = region == 1;              % true where a grid point is bone
S.brain_idx = find(S.brain);          % positions of the brain points inside the volume
S.brain_pts = [X(S.brain_idx), Y(S.brain_idx), Z(S.brain_idx)];   % G x 3 list of brain points
end
