function S = fus_setup()
%FUS_SETUP  Physical constants, head model and grid for the focused-ultrasound sim.
%   Returns a struct S (a struct is a bundle of named fields, like S.f0).
%
%   Simplified 2D model (state this in the report):
%     - uniform brain/water, c = 1500 m/s
%     - skull = ring with uneven thickness and faster sound speed (2800 m/s)
%     - each transducer element = 2D point source, p ~ exp(-j k r)/sqrt(r)
%     - skull effect = straight-ray phase delay + amplitude loss (not a full
%       wave solver; k-Wave replaces this later)

S.f0       = 500e3;               % 500 kHz: low enough to get through skull
S.c_tissue = 1500;                % m/s
S.c_skull  = 2800;                % m/s, bone is faster
S.k        = 2*pi*S.f0 / S.c_tissue;
S.lambda   = S.c_tissue / S.f0;   % 3 mm wavelength

S.n_el  = 64;                     % transducer elements
S.pitch = S.lambda / 2;           % lambda/2 spacing -> no grating lobes (same rule as the mics)

S.R_head    = 0.070;              % outer skull radius (m)
S.skull_t   = 0.006;              % mean skull thickness (m)
S.skull_var = 0.004;              % thickness varies +/- 4 mm around the head
S.atten_db  = 6;                  % amplitude loss for one pass through the skull

% Inner skull radius as a function of angle (anonymous function: @(input) expression)
S.skull_inner = @(th) S.R_head - (S.skull_t + S.skull_var*sin(3*th));

S.gx = linspace(-0.08, 0.08, 161);    % 1 mm grid, 16 x 16 cm slice
S.gy = linspace(-0.08, 0.08, 161);
[S.X, S.Y] = meshgrid(S.gx, S.gy);    % every grid point's x and y
S.inside_brain = hypot(S.X, S.Y) < S.skull_inner(atan2(S.Y, S.X));
end
