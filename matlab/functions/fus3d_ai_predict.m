function t_skull = fus3d_ai_predict(A, el, target)
%FUS3D_AI_PREDICT  The neural network's guess of each element's skull time shift.
%   t_skull = fus3d_ai_predict(A, el, target)
%     A      : the network, either
%                - the struct saved by ai_skull_correction.m (trained in MATLAB), or
%                - the struct saved by ai_import_network.m (trained in Python by ai/train.py)
%     el     : N x 3 element positions (m), head coordinates
%     target : [x y z] (m)
%     t_skull: N x 1 time shifts (s), same meaning as info.t_skull from fus3d_simulate
%
%   Use it as:  fus3d_simulate(S, T, target, true, t_correct=t_skull)
if isfield(A, 'net')                             % trained in MATLAB: a Deep Learning Toolbox network
    X = single(fus3d_ai_features(el, target));
    y = predict(A.net, X);                       % the network was trained on scaled numbers ...
    t_skull = double(y) * A.t_scale + A.t_mean;  % ... so undo the scaling to get seconds
    return
end

% Trained in Python: A holds the weight matrices themselves, and a network
% is nothing more than "multiply, add, bend" repeated. No toolbox needed.
x = fus3d_ai_features(el, target, A.freqs);      % N x inputs
for k = 1:numel(A.W)
    h = bend(x * A.W{k}.' + A.b{k}.', A.act);    % one layer: every row of x times the weights, plus the offsets
    if A.arch == "resmlp" && k > 1
        x = x + h;                               % skip connection: the layer adds to its input
    else
        x = h;
    end
end
y = x * A.W_out.' + A.b_out;
t_skull = y * A.t_scale + A.t_mean;
end

function y = bend(x, name)
% The non-linear step between layers ("activation"). Same formulas as PyTorch.
switch name
    case "relu", y = max(x, 0);
    case "tanh", y = tanh(x);
    case "gelu", y = 0.5 * x .* (1 + erf(x / sqrt(2)));
    case "silu", y = x ./ (1 + exp(-x));
    otherwise,   error('Unknown activation "%s".', name);
end
end
