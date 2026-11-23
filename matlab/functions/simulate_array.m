function mics = simulate_array(sig, theta_deg, mic_x, fs, c)
%SIMULATE_ARRAY  What each microphone of a linear array hears from one source.
%   mics = simulate_array(sig, theta_deg, mic_x, fs, c)
%     sig       : source signal (any shape, treated as one column)
%     theta_deg : arrival angle, 0 = broadside (straight in front of the array)
%     mic_x     : mic positions along the array in metres, e.g. (0:3)*0.04
%     fs        : sample rate (Hz),  c : speed of sound (m/s, default 343)
%   Returns an (n x M) matrix: one column per microphone.
%
%   Far-field model: the wave is a plane wave, so the mic at position x gets
%   the sound tau = x*sin(theta)/c seconds EARLIER than the mic at x = 0.

if nargin < 5, c = 343; end
sig = sig(:);                         % (:) turns any array into one column
n   = numel(sig);
f   = fft_freqs(n, fs);               % n x 1
tau = mic_x(:).' * sind(theta_deg) / c;   % 1 x M  (sind = sine of degrees)

% f (n x 1) times tau (1 x M) -> n x M matrix of phases ("implicit expansion").
% A time ADVANCE of tau is a phase of exp(+1j*2*pi*f*tau).
% Doing it in the frequency domain lets the delay be a fraction of a sample.
S    = fft(sig);
mics = ifft(S .* exp(1j*2*pi*f*tau), 'symmetric');   % 'symmetric' -> real output
end
