function X = fus3d_ai_features(el, target, freqs)
%FUS3D_AI_FEATURES  The numbers the neural network sees for each element-to-target ray.
%   X = fus3d_ai_features(el, target)     el : N x 3 elements (m),  target : [x y z] (m)
%   X : N x 42, one row per ray
%   X = fus3d_ai_features(el, target, freqs) uses other frequencies than the default [1 2 4]
%   (networks trained by ai/train.py remember which ones they were trained with).
%
%   A ray is described by (a) the direction from the target to the element
%   and (b) where the target is. Those six numbers would be enough in
%   principle. In practice a small network learns fine detail much better when
%   it is also given sines and cosines of its inputs at a few "frequencies"
%   (called Fourier features or positional encoding), so we add those.
if nargin < 3, freqs = [1 2 4]; end           % nargin = how many inputs the caller gave
target = target(:).';
v = el - target;
v = v ./ sqrt(sum(v.^2, 2));                 % unit direction, target -> element
base = [v, repmat(target / 0.05, size(el, 1), 1)];   % target in units of 5 cm, so all six numbers are about -1..1
X = base;
for f = freqs(:).'                           % by default three frequencies: slow, medium, fine
    X = [X, sin(pi*f*base), cos(pi*f*base)]; %#ok<AGROW>  (growing in a 3-step loop is fine)
end
end
