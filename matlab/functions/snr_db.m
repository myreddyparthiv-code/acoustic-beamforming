function s = snr_db(clean, noisy)
%SNR_DB  Signal-to-noise ratio (dB): everything in NOISY that isn't CLEAN counts as noise.
clean = clean(:);  noisy = noisy(:);
s = 10*log10(sum(clean.^2) / sum((noisy - clean).^2));
end
