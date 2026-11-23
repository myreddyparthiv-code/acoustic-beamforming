function e = band_energy(x, fs, f0, bw)
%BAND_ENERGY  Energy of signal x within +/- bw Hz of frequency f0.
%   Used to measure ONE source on its own when two sources overlap in time
%   (our target is 1 kHz and the interferer is 600 Hz).

if nargin < 4, bw = 15; end
X = abs(fft(x(:))).^2;
f = abs(fft_freqs(numel(x), fs));   % abs: count +f0 and -f0 bins together
e = sum(X(abs(f - f0) < bw));
end
