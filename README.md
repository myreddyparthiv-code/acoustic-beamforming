# Acoustic Array Beamforming

A pure-software project that simulates a microphone array, then uses
delay-and-sum beamforming to focus on one sound direction and weaken others.
It also adds a transmit-side extension: focused-ultrasound steering through a
model skull, with a live GUI that reports the focus.

## Setup (Windows)

Double-click `setup_env.cmd`, or run these commands:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Scripts

| File | What it does |
|---|---|
| `verify_bf.py` | Simulates a 4-mic array with a target at 30° and an interferer at −40°, then runs delay-and-sum. Prints the SNR before and after, and plots the beam pattern. |
| `final_bf.py` | A fuller analysis figure: target and interferer energy against steering angle, plus the theoretical array response. Saves `beam_analysis.png`. |
| `diag_bf.py` | A sign-convention check. It shows which delay sign makes the beam point at +θ rather than −θ. |
| `focused_ultrasound_nav.py` | Focused-ultrasound navigation. It runs as an interactive window: drag the transducer and target sliders, and the 2D pressure field is recomputed. The panel shows the peak intracranial pressure, the −6 dB focal size, the focal point and the targeting error, with skull phase correction on or off. `--save` writes two PNGs instead of opening the window. |

## Key ideas

- **Delay:** τ = x·sin θ / c. Fractional delays are applied as phase shifts in the frequency domain.
- **Spacing rule:** d ≤ λ/2. Wider spacing causes grating lobes (false beams).
- **Expected gain:** about 10·log10(N) dB against uncorrelated noise, which is about 6 dB for 4 mics.
- **Transmit focusing (ultrasound):** each element is phased so that its wave arrives at the target in step with the others. The uneven skull adds a phase error to each element, which shifts and blurs the focus. Skull correction subtracts that error.

## Limitations

The ultrasound part is a 2D model. It uses point sources and straight-ray skull
correction, not a full-wave solver such as k-Wave.

## AI disclosure

The code was drafted with Claude (Anthropic) and was reviewed and modified by
the project team.
