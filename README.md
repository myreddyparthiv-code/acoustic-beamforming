# Acoustic Array Beamforming

This project simulates a microphone array and uses delay-and-sum beamforming
to focus on one direction and weaken sound from others. It then runs the same
idea in transmit: a 256-element ultrasound array is focused through a real
skull shape in 3D, a small neural network learns the skull correction, and
3D Slicer shows the pressure field while MATLAB recomputes it.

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
| Deep Learning Toolbox | `ai_skull_correction.m` (training) and the "AI correction" switch in the live demo. |
| Medical Imaging, Image Processing | Reading CT scans for bone density (planned) |
| Parallel Computing | GPU k-Wave (planned) |
| k-Wave 1.4.1 (free, k-wave.org) | `verify_skull_kwave.m` only. The plain MATLAB version is enough; the C++/CUDA binaries are for the planned 3D runs. |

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
| `verify_fus3d.m` | Eleven PASS/FAIL checks of the 3D model against answers known in advance: O'Neil's solution for a focused bowl, bone lengths taken straight from the skull meshes, brute-force bone lengths, the focusing law, three textbook cases of the bone-plate formula, the sinc rule for delay rounding. Saves `figures/verify_fus3d.png`. |
| `verify_skull_kwave.m` | Tests the bone-plate formula against k-Wave, a full-wave solver, for a tilted 6.5 mm plate. Needs k-Wave and about 20 minutes. Saves `figures/verify_skull_kwave.png`. |
| `ai_skull_correction.m` | The AI part. Trains a small neural network to predict each element's skull time shift, tests it on set-ups it has not seen, and saves the network (`matlab/data/skull_net.mat`, already in the repository) and `figures/ai_skull_correction.png`. Needs the Deep Learning Toolbox and about 5 to 12 minutes. |
| `dsp_zplane_analysis.m` | The same systems seen in the z-plane: an array as a polynomial whose zeros are the beam nulls, IIR and FIR band-pass filters as pole-zero plots, and what rounding the firing delays to a clock costs. Saves three `figures/dsp_*.png`. |
| `fus3d_slicer_link.m` | The MATLAB half of the live 3D Slicer demo. See [`slicer/README.md`](slicer/README.md). |
| `functions/` | Helper functions: `simulate_array`, `delay_and_sum`, `band_energy`, `snr_db`, `fft_freqs`; `fus_setup`, `fus_simulate`, `fus_metrics` for the 2D model; `fus3d_setup`, `fus3d_pose`, `fus3d_simulate`, `fus3d_field`, `fus3d_propagator`, `fus3d_skull_layer`, `fus3d_region`, `fus3d_metrics` and `write_nrrd` for the 3D model; `fus3d_ai_features` and `fus3d_ai_predict` for the network. |

## 3D focused ultrasound

The transducer is a spherical bowl (150 mm radius of curvature, 180 mm
aperture) with 256 elements driven at 500 kHz, sitting 145 mm from the middle
of the head. The head is the skull of the Aubry et al. (2022) transcranial
ultrasound benchmark: its inner and outer bone surfaces, turned into 1 mm
cubes by `build_head_model.m`. The bone is 5 to 9 mm thick where the beam
crosses it. It is filled with one material, the benchmark's cortical bone:
2800 m/s, 1850 kg/m³, 4 dB/cm. Until December 2026 the head was a 70 mm ball
with an invented thickness pattern, and the numbers below were different.

Each element is a small disc, 8 mm across. A disc sends most of its sound
straight ahead and less to the side, and the model includes that (the piston
directivity 2·J₁(x)/x). The skull acts on each element separately. Where an
element's straight line to the target crosses the bone, the model treats the
bone as a flat plate with the thickness and tilt found at that spot, and uses
the textbook formula for a plane wave crossing a plate
(`functions/fus3d_skull_layer.m`). That one formula covers the reflection at
both faces, the echoes bouncing inside the bone, the absorption, and the way
all of these change when the wave meets the bone at an angle. Out of it come
two numbers per element: how much earlier the wave arrives, and how much of
it gets through. Firing every element so that its wave reaches the target at
the same instant is the delay-and-sum rule from the microphone part, run
backwards.

![Pressure field with skull correction off and on](figures/fus3d_field.png)

| Case | Peak (MPa) | Target error (mm) | −6 dB focus (mm) | Isppa (W/cm²) | MI |
|---|---|---|---|---|---|
| No skull | 1.07 | 0.06 | 3.0 × 3.0 × 13.3 | 38.4 | 1.52 |
| Skull, no correction | 0.33 | 1.24 | 3.9 × 3.7 × 15.0 | 3.7 | 0.47 |
| Skull, corrected | 0.50 | 0.07 | 3.3 × 3.0 × 13.2 | 8.3 | 0.70 |

The uneven bone spreads the element phases over 327°. Left alone, that moves
the focus 1.2 mm off target, nearly doubles its volume and cuts the peak to
0.33 MPa. Adding each element's skull time shift to the focusing law puts the
focus back within 0.1 mm and raises the peak to 0.50 MPa. What is still
missing against the no-skull case is energy the bone reflected or absorbed,
which no timing can recover. The elements meet the bone at 1° to 33° here.
Bone stops passing this kind of wave at 32°, so the outermost elements
contribute almost nothing.

The pressure scale is a choice: the array is calibrated to give 1 MPa at its
geometric focus in water. Read the MPa, Isppa and MI columns as comparisons
between cases.

The elements sit on a sunflower spiral. At this element count the spacing is
10 mm, more than three wavelengths, and a regular grid at that spacing throws
grating lobes 8 dB below the focus. The spiral keeps everything further than
10 mm from the focus below −28 dB (`figures/fus3d_layout.png`).

### How the model was checked

`verify_fus3d.m` runs eleven checks before any of this is trusted. Without a
skull the focus is 18.00 mm long, against 18.06 mm from O'Neil's exact on-axis
formula, and 3.44 mm wide against 3.53 mm from his shallow-bowl approximation.
The bone the model finds on nine test lines differs from the bone measured
directly on the skull meshes by 0.11 mm on average and 0.27 mm at worst, which
is the price of working with 1 mm cubes. The plate formula gives the three
answers every acoustics textbook lists: a plate made of water changes nothing,
a half-wavelength plate lets everything through, a quarter-wavelength plate
reflects the most.

`verify_skull_kwave.m` goes one step further and compares the plate formula
with k-Wave, which solves the wave equation on a grid and uses no formula at
all. For a 6.5 mm bone plate tilted by 0°, 10°, 20° and 28°, the fraction of
pressure that gets through agrees within 0.02 and the phase within 6°.

![Plate formula against k-Wave](figures/verify_skull_kwave.png)

The dashed line is the rule the model used before (bone length along a
straight ray, one fixed loss). It was close for waves meeting the bone
head-on and too generous at an angle. Note what this check does not cover:
k-Wave was run with bone as a fluid, the same assumption the formula makes,
and on a flat plate. It confirms the formula. It does not confirm that a real
skull behaves like a flat fluid plate.

## The AI part

Tracing 256 rays through the head gives the skull time shifts exactly, for
this model. `ai_skull_correction.m` asks whether a neural network can learn
to give those 256 numbers straight from the geometry. The network is small:
three layers of 256 units, about 140,000 weights. Its input is where the
target is and in which direction the element lies from it. Its output is one
number, that element's skull time shift.

It was trained on 1200 random transducer positions and targets (307,200 rays)
and tested on 200 set-ups it had never seen.

![What the network learned](figures/ai_skull_correction.png)

| On 200 unseen set-ups | No correction | AI correction | Exact (ray-traced) |
|---|---|---|---|
| Pressure at the target, median | 64 % | 97 % | 100 % |
| Pressure at the target, worst case | 11 % | 84 % | 100 % |
| Distance from target to focus, median of 40 | 2.1 mm | 0.4 mm | |

The network's time shifts are off by 17° of phase (rms), where the skull
effect it had to learn spreads over 62°. That is close enough to recover 97 %
of the pressure a perfect correction would give.

Be clear about what this shows. The network learned our model of one skull.
It is a stand-in for the ray tracer, it adds no physics, and it would have to
be retrained for another head. It is also no faster here, because tracing
256 rays takes about 10 ms. The recipe is the point: published work trains
the same kind of network on slow full-wave simulations, where the speed-up is
real. In the live demo the "AI correction" box makes MATLAB take the delays
from the network; the pressure field is still computed by the physics model,
so the numbers on screen show what the network's guess really does.

To try other network designs, train in PyTorch on the laptop's GPU, on Google
Colab or on a cloud machine: see [`ai/README.md`](ai/README.md).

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
dragged with the mouse, and two checkboxes switch skull correction on or off
and choose between the ray-traced correction and the neural network. MATLAB
answers each change with a new field and new numbers in about 50 ms. [`slicer/README.md`](slicer/README.md) has
the details.

The original plan was the MatlabBridge extension. In December 2026 the
extension catalog had MatlabBridge builds for Slicer 5.8 and none for 5.12,
so the two programs exchange plain files instead. Nothing has to be installed
and all of the physics stays in MATLAB.

## Roadmap

Done: the 2D model with its live window, the 3D model with a skull of real
shape and plate-formula bone physics, the check against k-Wave on a flat
plate, the neural network for the skull correction, and the 3D Slicer link.

1. Give the bone its real density from a CT scan.
2. Run **k-Wave** in 3D on the whole skull to measure how far the plate model
   is from a full-wave answer, and use those runs as training data.
3. Train a network on the k-Wave fields, as Park et al. did with a 3D cGAN,
   and send its prediction through the same Slicer link.

## Main ideas

- The steering delay is τ = x·sin θ / c. Fractional delays are applied as phase shifts in the frequency domain.
- Elements should sit no more than λ/2 apart. Wider spacing causes grating lobes unless the elements are placed irregularly.
- Summing M channels gains about 10·log₁₀(M) dB against uncorrelated noise.
- Transmit focusing delays each element so its wave arrives at the target in step with the others. An uneven skull adds a timing error to each element, which shifts and blurs the focus.
- The model is linear, so the whole field is a matrix times the element weights, p = E·w. The live link computes E once and reuses it.

## Limitations

Neither ultrasound model is a full-wave solver. For the 3D model in particular:

- Each element sees the skull as a flat plate at the spot where its straight
  line to the target crosses the bone. The line itself does not bend, and one
  skull effect per element is used for the whole field, though it is exact
  only at the target.
- Bone is treated as a fluid. Real bone also carries shear waves, which take
  over at steep angles where this model lets almost nothing through.
- An element is a flat disc with the textbook piston pattern. Real elements
  also interact with their neighbours.
- Brain tissue is lossless and has the sound speed of water.
- The skull has a real shape but one uniform bone material. Real bone has
  dense outer layers and a spongy middle, which changes speed and loss.
- The 2D model (`focused_ultrasound_nav.m`) still uses the old round phantom.

## AI disclosure

The code was drafted with Claude (Anthropic) and was reviewed and modified by
the project team. The 3D model, the z-plane script, the 3D Slicer link, the
k-Wave check and the neural-network script were added in December 2026 and
were also drafted with Claude.

## Skull data

The skull shape comes from the benchmark of Aubry et al., *J. Acoust. Soc.
Am.* 152, 1003 (2022). The meshes are in
[ucl-bug/transcranial-ultrasound-benchmarks](https://github.com/ucl-bug/transcranial-ultrasound-benchmarks)
(LGPL v3, Bradley Treeby, UCL). `matlab/data/head_model.mat` is derived from
them; see [`matlab/data/README.md`](matlab/data/README.md).

## License

The code in this repository is released under the [MIT License](LICENSE).

Two kinds of material are not ours and keep their own licences:

- `matlab/data/head_model.mat` is derived from the Aubry et al. benchmark skull
  meshes, which are LGPL v3 (see "Skull data" above).
- Results and figures computed from the TFUScapes dataset (for example
  `figures/nn3d_compare.png` and the tables in `ai/results3d/`) follow the
  dataset's non-commercial licence. The dataset itself and any weights trained
  on it are not included; `ai/download_external.py` fetches the data from its
  source.
