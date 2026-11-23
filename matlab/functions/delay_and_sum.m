function out = delay_and_sum(audio, fs, mic_x, theta_deg, c)
%DELAY_AND_SUM  Steer a linear mic array toward theta_deg and combine the mics.
%   out = delay_and_sum(audio, fs, mic_x, theta_deg, c)
%     audio : (n x M) recording, one column per microphone
%   Undoes the arrival-time differences for direction theta (the opposite
%   sign to simulate_array), then averages. Sound from theta adds up in step;
%   sound from other directions adds up out of step and gets weaker.

if nargin < 5, c = 343; end
n   = size(audio, 1);
f   = fft_freqs(n, fs);
tau = mic_x(:).' * sind(theta_deg) / c;   % 1 x M

X = fft(audio);                           % fft works on every column at once
Y = mean(X .* exp(-1j*2*pi*f*tau), 2);    % shift each mic, then average across mics
out = ifft(Y, 'symmetric');               % one inverse FFT for the summed signal
end
