%% SETUP_PROJECT  Run once per MATLAB session: adds paths and checks what's installed.
% Prints a checklist of the toolboxes this project uses. Nothing is installed
% or changed except MATLAB's search path for this session.

here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, 'functions'));
fprintf('Added %s to the MATLAB path.\n\n', fullfile(here, 'functions'));

v = ver;  names = {v.Name};                    % every installed toolbox
need = { ...
  'Signal Processing Toolbox',    'filters/FFT helpers for the mic-array part'
  'Deep Learning Toolbox',        '3D cGAN (later)'
  'Medical Imaging Toolbox',      'read CT/MRI (DICOM, NIfTI) for skull models'
  'Image Processing Toolbox',     'skull segmentation, volume resizing'
  'Parallel Computing Toolbox',   'GPU use (training + k-Wave gpuArray)'
  'k-Wave Toolbox',               'full-wave ultrasound simulation'};

fprintf('%-30s %-10s %s\n', 'Toolbox', 'Status', 'Used for');
for i = 1:size(need, 1)
    ok = any(strcmp(names, need{i,1}));
    fprintf('%-30s %-10s %s\n', need{i,1}, ternary_str(ok, 'OK', 'MISSING'), need{i,2});
end

% k-Wave's fast C++/CUDA solver is a separate download (k-wave.org)
kw = fileparts(which('kspaceFirstOrder3D'));
if isempty(kw)
    fprintf('\nk-Wave not found on the path.\n');
elseif ~exist(fullfile(kw, 'binaries'), 'dir')
    fprintf('\nk-Wave C++/CUDA binaries: MISSING (put them in %s)\n', fullfile(kw, 'binaries'));
else
    fprintf('\nk-Wave C++/CUDA binaries folder: found\n');
end

function s = ternary_str(c, a, b)
if c, s = a; else, s = b; end
end
