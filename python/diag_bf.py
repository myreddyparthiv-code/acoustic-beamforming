
import numpy as np
fs, c, d = 16000, 343.0, 0.04
mic_x = np.arange(4) * d
n = 48000
t = np.arange(n)/fs
target = np.sin(2*np.pi*1000*t)
interferer = np.sin(2*np.pi*600*t)

def sim(signal, th_deg, sign):
    th = np.deg2rad(th_deg); freqs = np.fft.rfftfreq(n, 1/fs); S = np.fft.rfft(signal)
    out = np.zeros((n, len(mic_x)))
    for m, x in enumerate(mic_x):
        tau = x*np.sin(th)/c
        out[:, m] = np.fft.irfft(S*np.exp(sign*1j*2*np.pi*freqs*tau), n)
    return out

def bf(audio, th_deg, sign):
    th = np.deg2rad(th_deg); freqs = np.fft.rfftfreq(n, 1/fs)
    out = np.zeros(n)
    for m, x in enumerate(mic_x):
        tau = x*np.sin(th)/c
        out += np.fft.irfft(np.fft.rfft(audio[:, m])*np.exp(sign*1j*2*np.pi*freqs*tau), n)
    return out/len(mic_x)

def band_e(x, f):
    X = np.abs(np.fft.rfft(x))**2; fr = np.fft.rfftfreq(n, 1/fs)
    return np.sum(X[(fr>f-15)&(fr<f+15)])

for sname, s in [("+", 1.0), ("-", -1.0)]:
    mics = sim(target, 30, s) + sim(interferer, -40, s)
    e1k = [band_e(bf(mics, a, -1.0), 1000) for a in range(-90, 91, 5)]
    e600 = [band_e(bf(mics, a, -1.0), 600) for a in range(-90, 91, 5)]
    a1k = list(range(-90, 91, 5)); a600 = a1k
    print(f"sim sign {sname}: 1kHz best at {a1k[int(np.argmax(e1k))]} deg (want 30); 600Hz best at {a600[int(np.argmax(e600))]} deg (want -40)")
    print("  1k peak/edge dB: %.1f  600 peak/suppressed@30 dB: %.1f" % (
        10*np.log10(max(e1k)/min(e1k)), 10*np.log10(max(e600)/band_e(bf(mics, 30, -1.0), 600))))
