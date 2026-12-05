# Acoustic Array Beamforming

This project simulates a microphone array and uses delay-and-sum beamforming
to focus on one direction and weaken sound from others. It then runs the same
idea in transmit: a 256-element ultrasound array is focused through a real
skull shape in 3D, and 3D Slicer shows the pressure field while MATLAB recomputes it.

The main code is **MATLAB**, in [`matlab/`](matlab). The [`slicer/`](slicer)
folder holds two short Python scripts that draw MATLAB's results in 3D Slicer.
They do no physics. An earlier Python version of the microphone part is kept
in [`python/`](python) for a possible later port.

## Setup (MATLAB R2026a)

1. Open MATLAB and change to the `matlab/` folder.
2. Run `setup_project`. It adds `functions/` to MATLAB's path and lists which
   of the toolboxes below are installed.

| Needs | Used by |
|---|---|
| Signal Processing Toolbox | `dsp_zplane_analysis.m` (filter design, group delay). Everything else runs on base MATLAB. |
| 3D Slicer 5.x | The scripts in `slicer/`. Tested on 5.12.3. Free from download.slicer.org. |
| Deep Learning Toolbox | 3D cGAN (planned) |
| Medical Imaging, Image Processing | Reading CT scans for bone density (planned) |
| Parallel Computing | GPU training and GPU k-Wave (planned) |
| k-Wave 1.4.1 + C++/CUDA binaries | Full-wave ultrasound simulation (planned) |

To run a script from a terminal instead of the MATLAB desktop, put two extra
commands after it:

```
matlab -batch "focused_ultrasound_3d; close all force; pause(15)"
```

On R2026a, MATLAB stayed open after every batch run that had drawn a figure
(seven runs out of seven) unless the figures were closed and it then waited
about 15 seconds (two out of two). The script's results were complete either
way. Scripts that draw nothing, like `fus3d_slicer_link`, exit normally.

## Scripts

| File | What it does |
|---|---|
| `verify_bf.m` | Simulates a 4-mic array with a target at +30° and an interferer at −40°. Prints the SNR before and after beamforming, the noise-only gain against the 10·log₁₀(M) rule, and where each source is found. Saves `figures/verify_bf.png`. |
| `beam_analysis.m` | Runs three report experiments: the theoretical beam pattern, SNR gain against mic count, and grating lobes from wide spacing. Saves `figures/beam_analysis.png`. |
| `sign_check.m` | Shows that a sign mismatch between simulator and beamformer makes the beam point at −θ instead of +θ. |
| `focused_ultrasound_nav.m` | The 2D model. Opens a live window with sliders for transducer angle, transducer distance and target position. It reports the peak intracranial pressure, the −6 dB focal size, the focal point, the target error and the update rate, with skull phase correction switchable. `focused_ultrasound_nav('save')` writes PNGs instead of opening the window. |
| `focused_ultrasound_3d.m` | The 3D model. Aims a 256-element bowl array through a real skull shape at an off-centre target, with and without skull correction. Saves `figures/fus3d_field.png`, `fus3d_profiles.png` and `fus3d_layout.png`, the results table `fus3d_results.csv`, and the volumes 3D Slicer opens (`slicer/data/`). Takes about a minute. |
| `build_head_model.m` | Turns the two skull meshes of the Aubry et al. benchmark into the 1 mm head model `matlab/data/head_model.mat`. That file is already in the repository, so this only needs running to rebuild it (it downloads the meshes, 13 MB). |
| `verify_fus3d.m` | Ten PASS/FAIL checks of the 3D model against answers known in advance: O'Neil's solution for a focused bowl, bone lengths taken straight from the skull meshes, brute-force bone lengths, the focusing law, the sinc rule for delay rounding. Saves `figures/verify_fus3d.png`. |
| `dsp_zplane_analysis.m` | The same systems seen in the z-plane: an array as a polynomial whose zeros are the beam nulls, IIR and FIR band-pass filters as pole-zero plots, and what rounding the firing delays to a clock costs. Saves three `figures/dsp_*.png`. |
| `fus3d_slicer_link.m` | The MATLAB half of the live 3D Slicer demo. See [`slicer/README.md`](slicer/README.md). |
| `functions/` | Helper functions: `simulate_array`, `delay_and_sum`, `band_energy`, `snr_db`, `fft_freqs`; `fus_setup`, `fus_simulate`, `fus_metrics` for the 2D model; `fus3d_setup`, `fus3d_pose`, `fus3d_simulate`, `fus3d_field`, `fus3d_propagator`, `fus3d_region`, `fus3d_metrics` and `write_nrrd` for the 3D model. |

## 3D focused ultrasound

The transducer is a spherical bowl (150 mm radius of curvature, 180 mm
aperture) with 256 elements driven at 500 kHz, sitting 145 mm from the middle
of the head. The head is the skull of the Aubry et al. (2022) transcranial
ultrasound benchmark: its inner and outer bone surfaces, turned into 1 mm
cubes by `build_head_model.m`. The bone is 5 to 9 mm thick where the beam
crosses it. It is filled with one material, the benchmark's cortical bone:
2800 m/s, 1850 kg/m³, 4 dB/cm. Until December 2026 the head was a 70 mm ball
with an invented thickness pattern, and the numbers below were different.

Each element is a point source, and the skull acts on each element separately.
A wave that crosses bone on its straight line from element to target arrives
early, because bone is faster than water, and weaker, because some of it is
reflected and absorbed. Firing every element so that its wave reaches the
target at the same instant is the delay-and-sum rule from the microphone part,
run backwards.

![Pressure field with skull correction off and on](figures/fus3d_field.png)

| Case | Peak (MPa) | Target error (mm) | −6 dB focus (mm) | Isppa (W/cm²) | MI |
|---|---|---|---|---|---|
| No skull | 1.17 | 0.25 | 3.0 × 3.0 × 13.4 | 45.3 | 1.65 |
| Skull, no correction | 0.47 | 1.05 | 3.2 × 3.4 × 13.8 | 7.3 | 0.66 |
| Skull, corrected | 0.60 | 0.25 | 3.0 × 3.0 × 13.4 | 12.1 | 0.85 |

The uneven bone spreads the element phases over 271°. Left alone, that moves
the focus 1.1 mm off target and cuts the peak to 0.47 MPa. Adding each
element's skull time shift to the focusing law puts the focus back within
0.3 mm and raises the peak to 0.60 MPa. What is still missing against the
no-skull case is absorbed or reflected energy, which no timing can recover.

The pressure scale is a choice: the array is calibrated to give 1 MPa at its
geometric focus in water. (The demo target is closer to the bowl than that
point, hence 1.17 MPa without a skull.) Read the MPa, Isppa and MI columns as
comparisons between cases.

The elements sit on a sunflower spiral. At this element count the spacing is
10 mm, more than three wavelengths, and a regular grid at that spacing throws
grating lobes only 5 dB below the focus. The spiral keeps everything further
than 10 mm from the focus below −19 dB (`figures/fus3d_layout.png`).

`verify_fus3d.m` checks the model before any of this is trusted. Without a
skull the focus is 18.06 mm long, against 18.06 mm from O'Neil's exact on-axis
formula, and 3.45 mm wide against 3.53 mm from his shallow-bowl approximation.
The bone the model finds on nine test lines differs from the bone measured
directly on the skull meshes by 0.11 mm on average and 0.27 mm at worst, which
is the price of working with 1 mm cubes.

## The z-plane view

`dsp_zplane_analysis.m` connects the project to pole-zero analysis.

- A uniform N-element array is the polynomial 1 + z + … + z^(N−1), with
  z = e^(jψ) and ψ = 2π(d/λ)(sin θ − sin θ₀). Its zeros on the unit circle are
  the beam nulls. Real angles only reach an arc of 2d/λ turns of the circle.
  Spacing above λ/2 wraps past one full turn, which is a grating lobe. The
  4-mic array of `verify_bf.m` reaches only 0.14 of a turn at 600 Hz and never
  gets to a zero, so it takes just 1.4 dB off the interferer.
- A Butterworth band-pass around 500 kHz has poles at radius 0.90 to 0.93 and
  a delay that changes across the band. A 61-tap FIR has zeros only and delays
  every frequency by exactly 30 samples. In a beamformer one sample at 5 MHz
  is 36° of phase at 500 kHz, so all channels must share the same filter delay.
- A firing delay is z^(−D), and hardware only offers whole numbers of clock
  ticks. Rounding the 256 delays leaves sinc(f₀/fs) of the exact focal
  pressure: 90 % with a 2 MHz clock, 99.6 % at 10 MHz. The 3D simulation
  follows that rule to within one point from 1.5 MHz up. At 1 MHz, only two
  ticks per cycle, it gives 60 % against the rule's 64 %.

![Delay rounding](figures/dsp_delay_quantization.png)

## 3D Slicer

![Live view in 3D Slicer](figures/slicer_live.png)

1. Run `matlab/focused_ultrasound_3d.m` once. It writes the head and both
   pressure fields to `slicer/data/`.
2. Double-click `slicer/open_in_slicer.cmd` to look at that saved result, or
   `slicer/start_live.cmd` for the live demo.

In the live demo the sliders move the transducer, the green target can be
dragged with the mouse, and a checkbox switches skull correction. MATLAB
answers each change with a new field and new numbers, about ten times a second
on the laptop this was written on. [`slicer/README.md`](slicer/README.md) has
the details.

The original plan was the MatlabBridge extension. In December 2026 the
extension catalog had MatlabBridge builds for Slicer 5.8 and none for 5.12,
so the two programs exchange plain files instead. Nothing has to be installed
and all of the physics stays in MATLAB.

## Roadmap

Done: the 2D model with its live window, the 3D model with a phase-screen
skull of real shape, and the 3D Slicer link.

1. Give the bone its real density from a CT scan and replace the straight-ray
   skull model with **k-Wave** runs. These become the training data.
2. Train a **3D cGAN** in the Deep Learning Toolbox to predict the field quickly.
3. Send the cGAN's prediction through the same Slicer link in place of the
   point-source model.

## Main ideas

- The steering delay is τ = x·sin θ / c. Fractional delays are applied as phase shifts in the frequency domain.
- Elements should sit no more than λ/2 apart. Wider spacing causes grating lobes unless the elements are placed irregularly.
- Summing M channels gains about 10·log₁₀(M) dB against uncorrelated noise.
- Transmit focusing delays each element so its wave arrives at the target in step with the others. An uneven skull adds a timing error to each element, which shifts and blurs the focus.
- The model is linear, so the whole field is a matrix times the element weights, p = E·w. The live link computes E once and reuses it.

## Limitations

Neither ultrasound model is a full-wave solver. For the 3D model in particular:

- The skull changes each element's timing and strength but not its direction.
  There is no refraction, no reverberation inside the bone and no shear wave.
  Real skulls do all three, more so at steep angles.
- Elements radiate equally in every direction, which flatters steering far
  off axis.
- Brain tissue is lossless and has the sound speed of water.
- The skull has a real shape but one uniform bone material. Real bone has
  dense outer layers and a spongy middle, which changes speed and loss.
- The 2D model (`focused_ultrasound_nav.m`) still uses the old round phantom.

## AI disclosure

The code was drafted with Claude (Anthropic) and was reviewed and modified by
the project team. The 3D model, the z-plane script and the 3D Slicer link were
added in December 2026 and were also drafted with Claude.

## Skull data

The skull shape comes from the benchmark of Aubry et al., *J. Acoust. Soc.
Am.* 152, 1003 (2022). The meshes are in
[ucl-bug/transcranial-ultrasound-benchmarks](https://github.com/ucl-bug/transcranial-ultrasound-benchmarks)
(LGPL v3, Bradley Treeby, UCL). `matlab/data/head_model.mat` is derived from
them; see [`matlab/data/README.md`](matlab/data/README.md).
