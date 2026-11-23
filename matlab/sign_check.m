%% SIGN_CHECK  Why the sign of the delay matters.
% If the simulator and the beamformer disagree about which mic hears the sound
% first, the beam points to the MIRROR angle (-theta instead of +theta).
% This script simulates both conventions and shows where the 1 kHz target is found.

here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, 'functions'));

fs = 16000;  c = 343;  mic_x = (0:3) * 0.04;
t = (0:1/fs:3-1/fs)';
target = sin(2*pi*1000*t);
angles = -90:1:90;

% Correct convention: simulate_array ADVANCES far mics, delay_and_sum undoes it.
mics_ok = simulate_array(target, 30, mic_x, fs, c);
% Wrong convention: flip the sign by simulating -theta (same as delaying instead of advancing).
mics_bad = simulate_array(target, -30, mic_x, fs, c);

for which = {'matching signs', 'flipped sign'}
    if strcmp(which{1}, 'matching signs'), m = mics_ok; else, m = mics_bad; end
    e = arrayfun(@(a) band_energy(delay_and_sum(m, fs, mic_x, a, c), fs, 1000), angles);
    [~, i] = max(e);
    fprintf('%-15s: 1 kHz target found at %+d deg (true +30)\n', which{1}, angles(i));
end
