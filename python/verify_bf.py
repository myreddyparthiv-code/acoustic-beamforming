
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fs, c, d = 16000, 343.0, 0.04
mic_x = np.arange(4) * d
t = np.arange(0, 3, 1/fs)
target = np.sin(2*np.pi*1000*t)
interferer = np.sin(2*np.pi*600*t)

def simulate_array(signal, theta_deg, mic_x, fs, c=343.0):
    theta = np.deg2rad(theta_deg); n = len(signal)
    freqs = np.fft.rfftfreq(n, 1/fs); S = np.fft.rfft(signal)
    out = np.zeros((n, len(mic_x)))
    for m, x in enumerate(mic_x):
        tau = x * np.sin(theta) / c
        out[:, m] = np.fft.irfft(S * np.exp(+1j*2*np.pi*freqs*tau), n)
    return out

def delay_and_sum(audio, fs, mic_x, theta_deg, c=343.0):
    theta = np.deg2rad(theta_deg); n = audio.shape[0]
    freqs = np.fft.rfftfreq(n, 1/fs); out = np.zeros(n)
    for m, x in enumerate(mic_x):
        tau = x * np.sin(theta) / c
        out += np.fft.irfft(np.fft.rfft(audio[:, m]) * np.exp(-1j*2*np.pi*freqs*tau), n)
    return out / len(mic_x)

def snr_db(clean, noisy):
    noise = noisy - clean
    return 10*np.log10(np.sum(clean**2)/np.sum(noise**2))

np.random.seed(0)
mics = (simulate_array(target, 30, mic_x, fs)
        + simulate_array(interferer, -40, mic_x, fs)
        + 0.3*np.random.randn(len(t), 4))

steered = delay_and_sum(mics, fs, mic_x, 30)
print("Single mic SNR: %.2f dB" % snr_db(target, mics[:,0]))
print("Beamformed SNR: %.2f dB" % snr_db(target, steered))

angles = np.arange(-90, 91, 1)
power = np.array([np.mean(delay_and_sum(mics, fs, mic_x, a)**2) for a in angles])
peak = angles[np.argmax(power)]
print("DOA peak:", peak)
# interference rejection: steer to -40 and to 30, compare 600Hz energy
s30 = delay_and_sum(mics, fs, mic_x, 30); s40 = delay_and_sum(mics, fs, mic_x, -40)
def band_energy(x, f, fs=16000):
    X = np.abs(np.fft.rfft(x))**2; fr = np.fft.rfftfreq(len(x), 1/fs)
    return np.sum(X[(fr>f-20)&(fr<f+20)])
print("600 Hz energy steer@30: %.1f  steer@-40: %.1f  (ratio %.1f dB)" % (
    band_energy(s30,600), band_energy(s40,600), 10*np.log10(band_energy(s40,600)/band_energy(s30,600))))

fig, axes = plt.subplots(1, 2, figsize=(11,4))
axes[0].plot(angles, 10*np.log10(power))
axes[0].axvline(30, ls="--", c="r", label="target 30 deg")
axes[0].axvline(-40, ls="--", c="g", label="interferer -40 deg")
axes[0].set_xlabel("Steering angle (deg)"); axes[0].set_ylabel("Output power (dB)")
axes[0].set_title("Beamformer output power sweep"); axes[0].legend(); axes[0].grid(True)

f0 = 1000
th = np.deg2rad(np.arange(-90, 91))
k = 2*np.pi*f0/c
resp = np.abs(np.sum(np.exp(1j*k*np.outer(np.sin(th), mic_x)), axis=1))/4
axes[1].plot(np.arange(-90,91), 20*np.log10(resp+1e-9))
axes[1].set_xlabel("Angle (deg)"); axes[1].set_ylabel("Response (dB)")
axes[1].set_title("Theoretical array response @ 1 kHz"); axes[1].grid(True)
plt.tight_layout(); plt.savefig("beam_pattern.png", dpi=130)
print("saved plot")
