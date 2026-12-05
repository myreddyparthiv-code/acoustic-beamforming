function write_nrrd(filename, V, origin_mm, spacing_mm)
%WRITE_NRRD  Save a 3D array as a .nrrd volume that 3D Slicer opens directly.
%   write_nrrd(filename, V, origin_mm, spacing_mm)
%     V          : 3D array V(ix,iy,iz), x = Right, y = Anterior, z = Superior
%     origin_mm  : [x y z] position of voxel V(1,1,1) in millimetres
%     spacing_mm : voxel size in millimetres (one number, or [dx dy dz])
%
%   A .nrrd file is a short text header (size, spacing, position), a blank
%   line, then the raw numbers. Slicer reads it by drag-and-drop.
%   single -> float volume (pressure), int16 -> CT-like image, uint8 -> label map.

if isscalar(spacing_mm), spacing_mm = [1 1 1]*spacing_mm; end
switch class(V)
    case 'single', type = 'float';
    case 'int16',  type = 'short';
    case 'uint8',  type = 'uchar';
    otherwise, error('write_nrrd: convert V to single, int16 or uint8 first (got %s)', class(V));
end

fid = fopen(filename, 'w', 'ieee-le');               % 'ieee-le' = little-endian bytes, as the header says
if fid < 0, error('write_nrrd: cannot open %s', filename); end
fprintf(fid, 'NRRD0004\n');
fprintf(fid, '# written by write_nrrd.m (acoustic-beamforming project)\n');
fprintf(fid, 'type: %s\n', type);
fprintf(fid, 'dimension: 3\n');
fprintf(fid, 'space: right-anterior-superior\n');
fprintf(fid, 'sizes: %d %d %d\n', size(V,1), size(V,2), size(V,3));
fprintf(fid, 'space directions: (%g,0,0) (0,%g,0) (0,0,%g)\n', spacing_mm);
fprintf(fid, 'kinds: domain domain domain\n');
fprintf(fid, 'endian: little\n');
fprintf(fid, 'encoding: raw\n');
fprintf(fid, 'space origin: (%g,%g,%g)\n', origin_mm);
fprintf(fid, '\n');                                  % blank line = end of header
fwrite(fid, V, class(V));                            % MATLAB writes V(:) with x changing fastest, as NRRD expects
fclose(fid);
end
