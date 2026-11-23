function f = fft_freqs(n, fs)
%FFT_FREQS  Frequency (Hz) of each bin of fft(x) for a signal of length n.
%   MATLAB's fft returns bins in the order 0, +f, ..., then the negative
%   frequencies. We need the real frequency of each bin to apply a time
%   delay as a phase shift:  delay tau  <=>  multiply by exp(-1j*2*pi*f*tau).
%
%   Returns a COLUMN vector (n x 1), so it lines up with fft of a column signal.

k = [0:floor((n-1)/2), -floor(n/2):-1]';   % bin index: positives, then negatives
f = k * fs / n;
end
