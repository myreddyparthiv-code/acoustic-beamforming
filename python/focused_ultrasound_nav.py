"""
Simulation-guided focused-ultrasound navigation (pure-software version).

Idea (from the 3D Slicer demo video): you move an ultrasound transducer around
a head, a fast acoustic simulation re-runs (~4 Hz), and the GUI reports
  - peak pressure inside the "brain",
  - size of the acoustic focus (-6 dB width),
  - where the focal point actually landed.

How it links to our beamforming project:
  Receive beamforming = delay each MIC so sound from one direction lines up.
  Transmit beamforming (this file) = delay each TRANSDUCER ELEMENT so the waves
  all arrive at the target point at the same time -> they add up -> a "focus".
  Same math (delay = distance / speed of sound), opposite direction.

Simplifications (say so in the report):
  - 2D slice, not 3D. Water/brain is uniform (c = 1500 m/s).
  - Skull = a curved band with higher sound speed. It shifts each element's
    phase (aberration) and weakens it. We use a straight-ray approximation,
    not a full wave solver like k-Wave.
  - Each element is a point source in 2D:  p ~ exp(-j k r) / sqrt(r).

Install:  pip install numpy matplotlib
Run:      python focused_ultrasound_nav.py          (interactive window)
          python focused_ultrasound_nav.py --save   (just writes a PNG, for testing)
"""
import sys
import time
import numpy as np
import matplotlib

SAVE_ONLY = "--save" in sys.argv
if SAVE_ONLY:
    matplotlib.use("Agg")  # no window needed when only saving
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, CheckButtons

# ---------------- physical setup ----------------
f0 = 500e3            # 500 kHz: typical for transcranial ultrasound (passes skull better)
c_tissue = 1500.0     # m/s, water/brain
c_skull = 2800.0      # m/s, bone is faster
k = 2 * np.pi * f0 / c_tissue
wavelength = c_tissue / f0          # 3 mm

n_el = 32                           # transducer elements
pitch = wavelength / 2              # lambda/2 spacing -> no grating lobes (same rule as mics!)

# Head: circle of radius 70 mm at origin, skull 6 mm thick
R_head, skull_t = 0.070, 0.006
skull_atten_db = 6.0                # amplitude loss per pass through skull (rough)

# Simulation grid (2D slice), 1 mm-ish resolution is fast enough for ~4 Hz
gx = np.linspace(-0.08, 0.08, 161)
gy = np.linspace(-0.08, 0.08, 161)
X, Y = np.meshgrid(gx, gy)

def skull_inner(theta):
    """Inner skull radius: thickness varies around the head (real skulls are uneven).
    Uneven bone = each element sees a different delay = blurred, shifted focus."""
    return R_head - (skull_t + 0.004 * np.sin(3 * theta))

inside_brain = np.hypot(X, Y) < skull_inner(np.arctan2(Y, X))


def skull_path_length(ex, ey, px, py):
    """Length of skull crossed on the straight line element -> target point.
    We sample the ray and count how much of it is inside the skull ring.
    Why: extra time in fast bone = phase error at the focus (aberration)."""
    s = np.linspace(0, 1, 60)
    rx = ex + s * (px - ex)
    ry = ey + s * (py - ey)
    r = np.hypot(rx, ry)
    in_skull = (r < R_head) & (r > skull_inner(np.arctan2(ry, rx)))
    seg = np.hypot(px - ex, py - ey) / (len(s) - 1)
    return in_skull.sum() * seg


def transducer_elements(angle_deg, dist):
    """Linear array placed outside the head, facing the centre.
    angle_deg = where around the head it sits; dist = distance from centre."""
    a = np.deg2rad(angle_deg)
    cx, cy = dist * np.cos(a), dist * np.sin(a)          # array centre
    tx, ty = -np.sin(a), np.cos(a)                       # direction along the array
    offs = (np.arange(n_el) - (n_el - 1) / 2) * pitch
    return cx + offs * tx, cy + offs * ty


def simulate(angle_deg, dist, target, correct_skull):
    ex, ey = transducer_elements(angle_deg, dist)
    tx_, ty_ = target
    p = np.zeros_like(X, dtype=complex)
    for i in range(n_el):
        # Focusing delay: phase so this element's wave arrives "in step" at target
        r_t = np.hypot(tx_ - ex[i], ty_ - ey[i])
        phase = k * r_t
        if correct_skull:
            # Phase correction: undo the extra phase the skull adds on the way to target
            L = skull_path_length(ex[i], ey[i], tx_, ty_)
            phase += -(2 * np.pi * f0) * L * (1 / c_skull - 1 / c_tissue)
        # Field from this element at every grid point
        r = np.hypot(X - ex[i], Y - ey[i]) + 1e-6
        # Skull effect per grid point: approximate with the path to the target
        # (cheap; a real solver would trace every point)
        L_t = skull_path_length(ex[i], ey[i], tx_, ty_)
        skull_phase = (2 * np.pi * f0) * L_t * (1 / c_skull - 1 / c_tissue)
        amp = 10 ** (-skull_atten_db * (L_t > 0) / 20)
        p += amp * np.exp(1j * (phase - k * r + skull_phase)) / np.sqrt(r)
    P = np.abs(p) / n_el
    P[~inside_brain] = np.nan            # only report pressure inside the brain
    return P, (ex, ey)


def width_6db(P, x0, y0, ux, uy):
    """-6 dB width of the focus along direction (ux, uy) through the peak.
    Walk outward both ways until pressure falls below half the peak."""
    from scipy.ndimage import map_coordinates   # interpolate P at any (x, y)
    s = np.arange(-0.06, 0.06, 0.0002)
    xs, ys = x0 + s * ux, y0 + s * uy
    col = (xs - gx[0]) / (gx[1] - gx[0]); row = (ys - gy[0]) / (gy[1] - gy[0])
    prof = map_coordinates(np.nan_to_num(P), [row, col], order=1)
    mid = len(s) // 2
    half = prof[mid] / 2
    hi = mid
    while hi < len(s) - 1 and prof[hi] >= half: hi += 1
    lo = mid
    while lo > 0 and prof[lo] >= half: lo -= 1
    return (s[hi] - s[lo]) * 1e3

def focus_metrics(P, angle_deg):
    """Peak pressure, where it is, and -6 dB focal size (lateral x axial, mm)."""
    iy, ix = np.unravel_index(np.nanargmax(P), P.shape)
    peak, fx, fy = P[iy, ix], gx[ix], gy[iy]
    a = np.deg2rad(angle_deg)
    axial = width_6db(P, fx, fy, np.cos(a), np.sin(a))     # along the beam
    lateral = width_6db(P, fx, fy, -np.sin(a), np.cos(a))  # across the beam
    return peak, (fx, fy), (lateral, axial)


# ---------------- GUI ----------------
state = dict(angle=20.0, dist=0.095, tx=0.010, ty=0.010, correct=False)

fig = plt.figure(figsize=(10, 7.5))
ax = fig.add_axes([0.07, 0.30, 0.58, 0.65])
info = fig.add_axes([0.68, 0.30, 0.30, 0.65]); info.axis("off")

def redraw(_=None):
    t0 = time.perf_counter()
    target = (state["tx"], state["ty"])
    P, (ex, ey) = simulate(state["angle"], state["dist"], target, state["correct"])
    peak, (fx, fy), diam = focus_metrics(P, state['angle'])
    ax.clear()
    ax.imshow(20 * np.log10(P / np.nanmax(P)), extent=[gx[0]*1e3, gx[-1]*1e3, gy[0]*1e3, gy[-1]*1e3],
              origin="lower", vmin=-20, vmax=0, cmap="inferno")
    th = np.linspace(0, 2*np.pi, 300)
    for rr in (R_head + 0*th, skull_inner(th)):
        ax.plot(rr*1e3*np.cos(th), rr*1e3*np.sin(th), color="w", lw=0.8)
    ax.plot(ex*1e3, ey*1e3, "c-", lw=4, label="transducer")
    ax.plot(target[0]*1e3, target[1]*1e3, "g+", ms=14, mew=2, label="planned target")
    ax.plot(fx*1e3, fy*1e3, "bx", ms=10, mew=2, label="actual focus")
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
    ax.set_title("Pressure field (dB re. peak), 2D slice")
    ax.legend(loc="lower left", fontsize=8)
    err = np.hypot(fx - target[0], fy - target[1]) * 1e3
    dt = time.perf_counter() - t0
    info.clear(); info.axis("off")
    info.text(0, 0.95, "Focus report", fontsize=13, weight="bold")
    info.text(0, 0.80,
              f"Peak intracranial pressure: {peak:.3f} (rel.)\n\n"
              f"Focal size (-6 dB):\n  lateral {diam[0]:.1f} x axial {diam[1]:.1f} mm\n\n"
              f"Focal point: ({fx*1e3:.1f}, {fy*1e3:.1f}) mm\n"
              f"Target error: {err:.1f} mm\n\n"
              f"Skull correction: {'ON' if state['correct'] else 'OFF'}\n"
              f"Update time: {dt*1e3:.0f} ms (~{1/dt:.1f} Hz)",
              fontsize=10, va="top", family="monospace")
    fig.canvas.draw_idle()
    return peak, diam, err, dt

if SAVE_ONLY:
    for corr in (False, True):
        state["correct"] = corr
        peak, diam, err, dt = redraw()
        name = f"fus_nav_{'corrected' if corr else 'uncorrected'}.png"
        fig.savefig(name, dpi=110)
        print(f"skull correction {corr}: peak={peak:.3f} focus={diam[0]:.1f}x{diam[1]:.1f}mm error={err:.1f}mm update={dt*1e3:.0f}ms -> {name}")
    sys.exit()

# Sliders: moving them re-runs the simulation, like dragging the transducer in Slicer
def make_slider(y, label, lo, hi, val, key, scale=1.0):
    s = Slider(fig.add_axes([0.15, y, 0.5, 0.03]), label, lo, hi, valinit=val / scale)
    def on(v):
        state[key] = v * scale
        redraw()
    s.on_changed(on)
    return s

sl = [make_slider(0.20, "Transducer angle (deg)", -180, 180, state["angle"], "angle"),
      make_slider(0.15, "Transducer dist (mm)", 80, 110, state["dist"], "dist", 1e-3),
      make_slider(0.10, "Target x (mm)", -40, 40, state["tx"], "tx", 1e-3),
      make_slider(0.05, "Target y (mm)", -40, 40, state["ty"], "ty", 1e-3)]
chk = CheckButtons(fig.add_axes([0.72, 0.08, 0.22, 0.08]), ["Skull phase correction"], [False])
def toggle(_):
    state["correct"] = not state["correct"]
    redraw()
chk.on_clicked(toggle)

redraw()
plt.show()
