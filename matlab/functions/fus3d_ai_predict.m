function t_skull = fus3d_ai_predict(A, el, target)
%FUS3D_AI_PREDICT  The neural network's guess of each element's skull time shift.
%   t_skull = fus3d_ai_predict(A, el, target)
%     A      : struct saved by ai_skull_correction.m  (A = load('data/skull_net.mat'))
%     el     : N x 3 element positions (m), head coordinates
%     target : [x y z] (m)
%     t_skull: N x 1 time shifts (s), same meaning as info.t_skull from fus3d_simulate
%
%   Use it as:  fus3d_simulate(S, T, target, true, t_correct=t_skull)
X = single(fus3d_ai_features(el, target));
y = predict(A.net, X);                       % the network was trained on scaled numbers ...
t_skull = double(y) * A.t_scale + A.t_mean;  % ... so undo the scaling to get seconds
end
