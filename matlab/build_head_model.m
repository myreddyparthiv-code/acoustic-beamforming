%% build_head_model.m
% Turns the two skull surface meshes of the transcranial-ultrasound benchmark
% into the voxel head model the 3D simulation uses: matlab/data/head_model.mat.
%
% You only need to run this if you want to rebuild that file. It is already in
% the repository, so everything else runs without this script.
%
% Source of the skull (please cite it in the report):
%   J.-F. Aubry et al., "Benchmark problems for transcranial ultrasound
%   simulation: Intercomparison of compressional wave models",
%   J. Acoust. Soc. Am. 152, 1003 (2022).
%   Meshes: https://github.com/ucl-bug/transcranial-ultrasound-benchmarks
%   (folder intercomparison/skull-stl, LGPL v3, by Bradley Treeby, UCL).
%   skull_outer.stl = outside of the bone, skull_inner.stl = inside of the
%   bone (the space that holds the brain, plus the spinal canal below it).
%
% What "voxel model" means here: a 3D grid of 1 mm cubes (voxels). For every
% cube we store how much of it is bone (0 to 1) and how much of it is inside
% the skull cavity (0 to 1). Storing fractions instead of yes/no keeps the bone
% surface smooth: a yes/no grid has 1 mm stair steps, and half a millimetre of
% bone already shifts the ultrasound phase by about 28 degrees at 500 kHz.
%
% Takes about a minute.

clear; clc;
here    = fileparts(mfilename('fullpath'));
datadir = fullfile(here, 'data');
stldir  = fullfile(datadir, 'skull-stl');
if ~exist(stldir, 'dir'), mkdir(stldir); end

%% 1) Get the two mesh files (13 MB together) if they are not here yet
base  = 'https://raw.githubusercontent.com/ucl-bug/transcranial-ultrasound-benchmarks/HEAD/intercomparison/skull-stl/';
names = {'skull_outer.stl', 'skull_inner.stl'};
for i = 1:2
    f = fullfile(stldir, names{i});
    if ~exist(f, 'file')
        fprintf('Downloading %s ...\n', names{i});
        websave(f, [base names{i}]);                 % websave = "save this web address as a file"
    end
end
outer = stlread(fullfile(stldir, names{1}));         % a "triangulation": .Points (N x 3, mm) and .ConnectivityList (M x 3)
inner = stlread(fullfile(stldir, names{2}));

%% 2) Our coordinates: millimetres from the middle of the brain cavity
% The mesh has x = left-right, y = back-front, z = feet-head, which is what 3D
% Slicer expects. Its origin is not in the middle of the brain, so we shift it.
% The model's point [0 0 0] is this point of the mesh:
head_centre = [0 -17 15];                            % mm, picked by eye from the mesh (middle of the cavity)
Vo = outer.Points - head_centre;
Vi = inner.Points - head_centre;

% Grid: 1 mm cubes around the whole skull (a few mm of margin on every side).
gx = -82:82;   gy = -100:102;   gz = -186:80;        % mm; these are the cube CENTRES

%% 3) How much of each cube lies inside each surface
tic;
[occ_outer, bad_o] = mesh_occupancy(Vo, outer.ConnectivityList, gx, gy, gz);
[occ_inner, bad_i] = mesh_occupancy(Vi, inner.ConnectivityList, gx, gy, gz);
fprintf('Voxelised both meshes in %.0f s. Columns that needed repair: %d (outer), %d (inner) of %d.\n', ...
        toc, bad_o, bad_i, 4*numel(gx)*numel(gy));

bone = max(occ_outer - occ_inner, 0);                % bone = inside the outer surface but not inside the inner one
% The inner surface also runs down the spinal canal. Below this height we call
% it "not brain" (the simulation only reports pressure inside the brain).
z_cut = -85;                                         % mm; about the level of the opening at the base of the skull
brain = occ_inner;
brain(:, :, gz < z_cut) = 0;

%% 4) A few numbers to check the result against an anatomy book
vox_cm3 = 1e-3;                                      % one 1 mm cube = 0.001 cm^3
fprintf('Cavity volume %.0f cm^3 (this is the whole space inside the bone, so it is larger than the brain itself), bone volume %.0f cm^3.\n', ...
        sum(brain(:))*vox_cm3, sum(bone(:))*vox_cm3);
fprintf('Skull outside: x %.0f..%.0f, y %.0f..%.0f, z %.0f..%.0f mm in model coordinates.\n', ...
        min(Vo(:,1)), max(Vo(:,1)), min(Vo(:,2)), max(Vo(:,2)), min(Vo(:,3)), max(Vo(:,3)));

%% 5) Exact answers for the model's self-check (verify_fus3d.m, check 3a)
% For nine straight lines from 200 mm outside the head to the head centre,
% work out the millimetres of bone on the line directly from the triangles of
% the two meshes. The voxel model never sees these numbers; verify_fus3d
% compares its own bone lengths with them.
check_dirs = [1 0 0; 0 1 0; 0 0 1; -1 0 0; 0 -1 0; 1 1 0; 1 0 1; 0.3 -0.8 0.5; -0.6 0.2 0.7];
check_dirs = check_dirs ./ sqrt(sum(check_dirs.^2, 2));     % make every row a unit vector
check_bone_mm = zeros(size(check_dirs, 1), 1);
for i = 1:size(check_dirs, 1)
    p0 = 200 * check_dirs(i, :);                            % start, mm
    in_outer = length_inside(Vo, outer.ConnectivityList, p0, [0 0 0]);
    in_inner = length_inside(Vi, inner.ConnectivityList, p0, [0 0 0]);
    check_bone_mm(i) = in_outer - in_inner;                 % inside the outer surface but not inside the inner one
end
fprintf('Exact bone on the nine check lines: %s mm\n', sprintf('%.2f ', check_bone_mm));

%% 6) Save (as whole numbers 0..255 to keep the file small)
gx_mm = gx;   gy_mm = gy;   gz_mm = gz;
bone_u8  = uint8(round(255*bone));
brain_u8 = uint8(round(255*brain));
source = ['Skull meshes skull_outer.stl and skull_inner.stl from ' ...
          'https://github.com/ucl-bug/transcranial-ultrasound-benchmarks (LGPL v3), ' ...
          'Aubry et al., J. Acoust. Soc. Am. 152, 1003 (2022). Voxelised by matlab/build_head_model.m.'];
save(fullfile(datadir, 'head_model.mat'), 'gx_mm', 'gy_mm', 'gz_mm', 'bone_u8', 'brain_u8', 'head_centre', 'source', ...
     'check_dirs', 'check_bone_mm');
info = dir(fullfile(datadir, 'head_model.mat'));
fprintf('Saved data/head_model.mat (%.1f MB).\n', info.bytes/1e6);

% Three slices through the head centre as a picture, to look at the result.
[~, ix] = min(abs(gx));   [~, iy] = min(abs(gy));   [~, iz] = min(abs(gz));
pic = @(b, br) flipud((0.45*br + b).');              % brain grey, bone white; .' and flipud put "up" at the top
imwrite(pic(squeeze(bone(:,:,iz)), squeeze(brain(:,:,iz))), fullfile(datadir, 'head_model_axial.png'));
imwrite(pic(squeeze(bone(:,iy,:)), squeeze(brain(:,iy,:))), fullfile(datadir, 'head_model_coronal.png'));
imwrite(pic(squeeze(bone(ix,:,:)), squeeze(brain(ix,:,:))), fullfile(datadir, 'head_model_sagittal.png'));
fprintf('Wrote three check pictures to data/head_model_*.png\n');

%% ---- local functions ----
function L = length_inside(V, F, p0, p1)
% Length (mm) of the straight line p0 -> p1 that lies inside the closed surface (V, F).
% p1 must be inside the surface and p0 outside it.
% Uses the Moller-Trumbore test: for every triangle, solve
%     p0 + t*d = A + u*(B - A) + v*(C - A)
% for t, u, v. The line hits the triangle when u >= 0, v >= 0, u + v <= 1,
% and the hit lies between p0 and p1 when 0 <= t <= 1.
d  = p1 - p0;
A  = V(F(:,1), :);   e1 = V(F(:,2), :) - A;   e2 = V(F(:,3), :) - A;
h  = cross(repmat(d, size(A, 1), 1), e2, 2);
a  = sum(e1 .* h, 2);
s  = p0 - A;
u  = sum(s .* h, 2) ./ a;
q  = cross(s, e1, 2);
v  = (q * d.') ./ a;
t  = sum(e2 .* q, 2) ./ a;
hit = abs(a) > 1e-12 & u >= 0 & v >= 0 & u + v <= 1 & t >= 0 & t <= 1;
t = sort(t(hit));
t = t([true; diff(t) > 1e-9]);                       % a hit exactly on a shared edge shows up twice
t = [t; 1];                                          % the line ends inside the surface
if mod(numel(t), 2) == 1, error('length_inside: odd number of crossings'); end
L = sum(t(2:2:end) - t(1:2:end)) * norm(d);          % (enter, leave) pairs
end

function [occ, n_bad] = mesh_occupancy(V, F, gx, gy, gz)
% Fraction of every grid cube that lies inside the closed surface (V, F).
%
% Method ("ray casting"): shoot straight lines up through the grid, parallel
% to z. Walking along such a line you are outside the surface, cross a
% triangle and are inside, cross the next one and are outside again, and so
% on. So the line's crossings, sorted by height, come in (enter, leave) pairs.
% Each cube gets 4 lines (a 2 x 2 pattern); the exact length of line inside
% the surface within the cube, averaged over the 4 lines, is its fraction.
nx = numel(gx);   ny = numel(gy);   nz = numel(gz);
xs = reshape([gx - 0.25; gx + 0.25], 1, []);         % 2 line positions per cube along x (mm)
ys = reshape([gy - 0.25; gy + 0.25], 1, []);
x0 = xs(1);   y0 = ys(1);   h = 0.5;                 % lines are 0.5 mm apart

% --- every place where a line crosses a triangle: which line, and at what height ---
nF  = size(F, 1);
col = cell(nF, 1);   zc = cell(nF, 1);               % a cell array holds a list of different-sized pieces
A = V(F(:,1), :);   B = V(F(:,2), :);   C = V(F(:,3), :);
for t = 1:nF
    a = A(t,:);   b = B(t,:);   c = C(t,:);
    % only the lines under this triangle's bounding box can hit it
    i1 = max(1, ceil((min([a(1) b(1) c(1)]) - x0)/h) + 1);   i2 = min(2*nx, floor((max([a(1) b(1) c(1)]) - x0)/h) + 1);
    j1 = max(1, ceil((min([a(2) b(2) c(2)]) - y0)/h) + 1);   j2 = min(2*ny, floor((max([a(2) b(2) c(2)]) - y0)/h) + 1);
    if i1 > i2 || j1 > j2, continue; end
    [I, J] = ndgrid(i1:i2, j1:j2);
    I = I(:);   J = J(:);                            % (:) makes them plain columns, whatever shape ndgrid returned
    px = xs(I).';   py = ys(J).';
    % "barycentric coordinates": the point is inside the triangle when all three are >= 0
    den = (b(2)-c(2))*(a(1)-c(1)) + (c(1)-b(1))*(a(2)-c(2));
    if abs(den) < 1e-12, continue; end               % triangle seen exactly edge-on: no crossing
    l1 = ((b(2)-c(2))*(px-c(1)) + (c(1)-b(1))*(py-c(2))) / den;
    l2 = ((c(2)-a(2))*(px-c(1)) + (a(1)-c(1))*(py-c(2))) / den;
    l3 = 1 - l1 - l2;
    in = l1 >= 0 & l2 >= 0 & l3 >= 0;
    if ~any(in), continue; end
    col{t} = I(in) + (J(in) - 1) * 2*nx;             % one number per line
    zc{t}  = l1(in)*a(3) + l2(in)*b(3) + l3(in)*c(3);   % height of the crossing
end
col = vertcat(col{:});   zc = vertcat(zc{:});
[~, order] = sortrows([col zc]);                     % by line, then by height
col = col(order);   zc = zc(order);

% --- turn the crossings of each line into (enter, leave) pairs and add up the covered length ---
occ   = zeros(nx, ny, nz);
edges = [gz - 0.5, gz(end) + 0.5];                   % cube boundaries along z
first = [1; find(diff(col) ~= 0) + 1];               % where each line's crossings start in the sorted list
last  = [first(2:end) - 1; numel(col)];
n_bad = 0;
for k = 1:numel(first)
    z = zc(first(k):last(k));
    z = z([true; diff(z) > 1e-6]);                   % a line through a shared triangle edge is counted twice: drop repeats
    if mod(numel(z), 2) == 1                         % odd number: a crossing was missed or doubled on this line
        n_bad = n_bad + 1;
        continue;                                    % skip this line; the cube keeps its other three
    end
    c  = col(first(k));
    i  = mod(c - 1, 2*nx) + 1;   j = floor((c - 1) / (2*nx)) + 1;
    ix = ceil(i/2);   iy = ceil(j/2);                % which cube column this line belongs to
    lo = z(1:2:end);   hi = z(2:2:end);              % enter and leave heights
    % length of [lo, hi] below each cube boundary, summed over the pairs; its
    % differences are the covered length inside each cube
    below = sum(min(max(edges, lo), hi) - lo, 1);
    occ(ix, iy, :) = occ(ix, iy, :) + reshape(diff(below), 1, 1, []) / 4;
end
occ = min(occ, 1);
end
