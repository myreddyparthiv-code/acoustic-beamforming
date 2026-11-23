# Acoustic Array Beamforming

This project simulates a microphone array and uses delay-and-sum beamforming
to focus on one direction and weaken sound from others. It also extends the
same idea to transmit focusing: focused ultrasound aimed through a model skull,
with a live window that reports the focus.

The main code is **MATLAB**, in [`matlab/`](matlab). An earlier Python version
is kept in [`python/`](python) for a possible later port.

## Setup (MATLAB R2026a)

1. Open MATLAB and change to the `matlab/` folder.
2. Run `setup_project`. It adds `functions/` to MATLAB's path and lists which
   of the toolboxes below are installed.

| Toolbox | Needed for |
|---|---|
| Signal Processing | Mic-array part (optional; the core code uses plain `fft`) |
| Deep Learning | 3D cGAN (planned) |
| Medical Imaging, Image Processing | Reading CT scans and building skull models (planned) |
| Parallel Computing | GPU training and GPU k-Wave (planned) |
| k-Wave 1.4.1 + C++/CUDA binaries | Full-wave ultrasound simulation (planned) |

## Scripts

| File | What it does |
|---|---|
| `verify_bf.m` | Simulates a 4-mic array with a target at +30° and an interferer at −40°. Prints the SNR before and after beamforming, the noise-only gain against the 10·log₁₀(M) rule, and where each source is found. Saves `figures/verify_bf.png`. |
| `beam_analysis.m` | Runs three report experiments: the theoretical beam pattern, SNR gain against mic count, and grating lobes from wide spacing. Saves `figures/beam_analysis.png`. |
| `sign_check.m` | Shows that a sign mismatch between simulator and beamformer makes the beam point at −θ instead of +θ. |
| `focused_ultrasound_nav.m` | Opens a live window with sliders for transducer angle, transducer distance and target position. It reports the peak intracranial pressure, the −6 dB focal size, the focal point, the target error and the update rate, with skull phase correction switchable. `focused_ultrasound_nav('save')` writes PNGs instead of opening the window. |
| `functions/` | Helper functions: `simulate_array`, `delay_and_sum`, `band_energy`, `snr_db`, `fft_freqs`, and `fus_setup`, `fus_simulate`, `fus_metrics` for the ultrasound part. |

## Roadmap

1. Replace the 2D point-source model in `fus_simulate` with **k-Wave** runs on
   CT-based skulls. These become the training data.
2. Train a **3D cGAN** in the Deep Learning Toolbox to predict the field quickly.
3. Show it live in **3D Slicer** through the **MatlabBridge** extension.

## Key ideas

- **Delay:** τ = x·sin θ / c. Fractional delays are applied as phase shifts in the frequency domain.
- **Spacing:** d ≤ λ/2. Wider spacing causes grating lobes.
- **Noise gain:** about 10·log₁₀(M) dB against uncorrelated noise.
- **Transmit focusing:** each element is phased so its wave arrives at the target in step with the others. An uneven skull adds a phase error to each element, which shifts and blurs the focus.

## Limitations

The ultrasound model is 2D. It uses point sources and a straight-ray skull
model, not a full-wave solver.

## AI disclosure

The code was drafted with Claude (Anthropic) and was reviewed and modified by
the project team.
