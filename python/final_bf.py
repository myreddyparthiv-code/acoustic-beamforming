
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fs, c, d = 16000, 343.0, 0.04
mic_x = np.arange(4)*d
n = 48000
t = np.arange(n)/fs
target = np.sin(2*np.pi*1000*t)
interferer = np.sin(2*np.pi*600*t)

def sim(signal, th_deg):
    th = np.deg2rad(th_deg); freqs = np.fft.rfftfreq(n, 1/fs); S = np.fft.rfft(signal)
    return np.stack([np.fft.irfft(S*np.exp(+1j*2*np.pi*freqs*(x*np.sin(th)/c)), n) for x in mic_x], axis=1)

def bf(audio, th_deg):
    th = np.deg2rad(th_deg); freqs = np.fft.rfftfreq(n, 1/fs)
    return sum(np.fft.irfft(np.fft.rfft(audio[:,m])*np.exp(-1j*2*np.pi*freqs*(x*np.sin(th)/c)), n) for m,x in enumerate(mic_x))/len(mic_x)

def band_e(x, f):
    X = np.abs(np.fft.rfft(x))**2; fr = np.fft.rfftfreq(n, 1/fs)
    return np.sum(X[(fr>f-15)&(fr<f+15)])

np.random.seed(0)
mics = sim(target, 30) + sim(interferer, -40) + 0.3*np.random.randn(n,4)

angles = np.arange(-90, 91, 1)
e1k  = np.array([band_e(bf(mics,a),1000) for a in angles])
e600 = np.array([band_e(bf(mics,a),600) for a in angles])
tot  = np.array([np.mean(bf(mics,a)**2) for a in angles])

f = np.array([600., 1000.])
th = np.deg2rad(np.arange(-90,91))
resp = {int(fi): np.abs(np.sum(np.exp(1j*(2*np.pi*fi/c)*np.outer(np.sin(th), mic_x)),axis=1))/4 for fi in f}

fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5))
a = axes[0,0]
a.plot(angles, 10*np.log10(e1k/e1k.max()), label="1 kHz (target) energy")
a.plot(angles, 10*np.log10(e600/e600.max()), label="600 Hz (interferer) energy")
a.axvline(30, ls="--", c="r"); a.axvline(-40, ls="--", c="g")
a.set_title("Band-limited steered response (the DOA that works)")
a.set_xlabel("Steering angle (deg)"); a.set_ylabel("Relative power (dB)"); a.legend(); a.grid(True)

a = axes[0,1]
a.plot(angles, 10*np.log10(tot/tot.max()))
a.axvline(30, ls="--", c="r", label="target 30"); a.axvline(-40, ls="--", c="g", label="interferer -40")
a.set_title("Naive total-power sweep (misleading: peaks blur together)")
a.set_xlabel("Steering angle (deg)"); a.set_ylabel("Relative power (dB)"); a.legend(); a.grid(True)

for ax, fi in [(axes[1,0],600),(axes[1,1],1000)]:
    ax.plot(np.arange(-90,91), 20*np.log10(resp[int(fi)]+1e-9))
    ax.axvline(-40 if fi==600 else 30, ls="--", c="purple")
    ax.set_title(f"Theoretical array response @ {int(fi)} Hz, d=4 cm")
    ax.set_xlabel("Angle (deg)"); ax.set_ylabel("Response (dB)"); ax.grid(True)

plt.tight_layout()
plt.savefig("beam_analysis.png", dpi=130)
print("suppression of 600Hz interferer when steered to 30: %.1f dB" % (10*np.log10(e600.max()/e600[angles==30][0])))
print("1kHz target gain at 30 vs single mic (uncorrelated noise only would be 6 dB): check noise-only run")
# noise-only check for the 6dB claim
noisy = 0.3*np.random.randn(n,4)
def snr_clean_gain():
    s_clean = sim(target, 30)
    b_clean = bf(s_clean, 30)
    nb = bf(noisy, 30); nm = noisy[:,0]
    return 10*np.log10(np.var(nm)/np.var(nb))
print("uncorrelated noise power reduction: %.2f dB (theory: 6.02)" % snr_clean_gain())
