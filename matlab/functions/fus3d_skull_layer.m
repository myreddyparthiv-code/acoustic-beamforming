function [t_skull, amp] = fus3d_skull_layer(S, L, cos_in)
%FUS3D_SKULL_LAYER  Time shift and amplitude change a bone plate gives a wave that hits it at an angle.
%   [t_skull, amp] = fus3d_skull_layer(S, L, cos_in)
%     L       : N x 1 length of bone along each slanted ray (m)
%     cos_in  : N x 1 cosine of the angle between ray and surface normal (1 = right angles)
%     t_skull : N x 1 change in arrival time (s, negative = earlier than through water)
%     amp     : N x 1 fraction of the pressure that gets through
%   Checked against the k-Wave full-wave solver in matlab/verify_skull_kwave.m.
%
% What a flat bone plate between water and brain does to a wave that hits it
% at an angle. Textbook result for a plane wave and three layers (water, bone,
% water-like brain); see e.g. Kinsler, Fundamentals of Acoustics, or
% Brekhovskikh, Waves in Layered Media.
%
%   thickness of the plate      h   = L * cos_in      (L is measured along the slanted ray)
%   along the surface, every layer shares the same wavenumber   kx = k1 * sin(angle)   (Snell's law)
%   through the surface         k1z = sqrt(k1^2 - kx^2),   k2z = sqrt(k2^2 - kx^2)
%   k2 is complex: its imaginary part is the absorption in bone.
%   "impedance" of each layer   Z = density * omega / kz
%   wave that comes out         W = 1 / ( cos(k2z*h) + j/2 * (Z1/Z2 + Z2/Z1) * sin(k2z*h) )
%
% W contains everything at once: the bone is faster (phase), reflects at both
% surfaces and echoes inside (amplitude and a little phase), absorbs, and past
% the critical angle (32 degrees here) k2z turns imaginary and almost nothing
% gets through. Shear waves, which do carry some sound past that angle in real
% bone, are not included.
cos_in = max(cos_in, 0.05);                             % a ray skimming the surface would divide by zero below
h   = L .* cos_in;
k1  = S.k;
kx  = k1 * sqrt(1 - cos_in.^2);
k1z = k1 * cos_in;
k2  = S.w / S.c_skull - 1j * S.alpha_np;                % complex wavenumber in bone
k2z = sqrt(k2^2 - kx.^2);                               % MATLAB's sqrt picks the root that decays into the bone
Z1  = S.rho_tissue * S.w ./ k1z;
Z2  = S.rho_skull  * S.w ./ k2z;
W   = 1 ./ (cos(k2z.*h) + 0.5j * (Z1./Z2 + Z2./Z1) .* sin(k2z.*h));
% W is measured across the plate. Without the plate the wave would have picked
% up the phase k1z*h over the same distance, so the CHANGE caused by the bone is
W   = W .* exp(1j * k1z .* h);
amp = abs(W);
% Turn the phase into a time shift. The main part is plain geometry (faster
% bone); adding the small remainder from angle() separately avoids jumps of a
% whole period, which angle() alone would make because it only knows -180..180 degrees.
t_geo   = h .* (real(k2z) - k1z) / S.w;
extra   = angle(W .* exp(1j * S.w * t_geo));
t_skull = t_geo - extra / S.w;
end
