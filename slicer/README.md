# 3D Slicer scripts

Two ways to look at the 3D focused-ultrasound model in 3D Slicer. Both only
draw. MATLAB does every calculation.

| File | What it is |
|---|---|
| `open_in_slicer.cmd` | Double-click: opens 3D Slicer with the saved result. |
| `fus_scene.py` | The script behind it. Loads `data/` and builds the scene. |
| `start_live.cmd` | Double-click: starts MATLAB and 3D Slicer for the live demo. |
| `fus_live.py` | The script behind that. Adds a control panel and talks to MATLAB. |
| `data/` | Written by `matlab/focused_ultrasound_3d.m`. Not in git (42 MB). |
| `live/` | Scratch files the two programs exchange. Not in git. |

Tested with 3D Slicer 5.12.3 and MATLAB R2026a on Windows 11. The scripts use
only what ships with Slicer (its own Python, numpy and VTK), so there is
nothing to `pip install`.

## Saved result

1. In MATLAB, run `matlab/focused_ultrasound_3d.m`. About a minute. It writes
   `data/head_ct.nrrd`, `data/head_brain.nrrd`, two pressure volumes in kPa,
   and `data/scene.json`.
2. Double-click `open_in_slicer.cmd`.

The slice views show the head in grey with the corrected pressure field on
top (blue is weak, red is strong, anything under 15 % of the peak is hidden).
The 3D view has the skull in bone colour, the brain in pink inside it, the 256
elements coloured by firing delay, and the −6 dB focal spot for both cases. A
round window is cut into the drawn skull so the brain can be seen. That cut is
only in the picture: MATLAB's model still uses the whole skull. The three
numbers at the top of `fus_scene.py` (`SKULL_OPACITY`, `BRAIN_OPACITY`,
`SKULL_WINDOW_MM`) change how solid the two surfaces look and how big the
window is. Red is with skull correction, yellow without.
The green cross is the planned target. A ring sitting on the cross means the
focus is on target.

Coordinates are millimetres from the head centre, and Slicer's R, A, S axes
are the model's x, y, z.

## Live demo

Double-click `start_live.cmd`. A black window starts MATLAB. MATLAB took ten
seconds to answer when it had been used recently and about two minutes on its
first start of the day. 3D Slicer opens meanwhile and its panel says "Waiting
for MATLAB" until then.

- The three sliders place the transducer: azimuth and elevation around the
  head, and distance from the head centre.
- Drag the green target in any view. The slice views follow it.
- Untick "Skull correction" to see the focus drift off target and weaken.
- Tick "AI correction" and MATLAB takes the skull time shifts from the neural
  network trained by `matlab/ai_skull_correction.m` in place of the ray
  tracer. The field is still computed by the physics model, so the numbers
  show what the network's guess really achieves. The last line of the
  readout says which correction is in use.
- "Show skull" and "Show brain" hide or show the two surfaces in the 3D view.
- "Save a screenshot" writes `figures/slicer_live.png` for the report.

Closing 3D Slicer stops MATLAB too, and the black window goes away about
three seconds later. Slicer first asks "Save before exit?", as it does for
any scene it did not load from a file. Pick the option that exits without
saving. Everything on screen is rebuilt from `data/` on the next start.

To run the halves by hand instead, type `fus3d_slicer_link` in MATLAB (from
the `matlab/` folder), then start Slicer with
`Slicer.exe --python-script fus_live.py`.

Measured on the development laptop: MATLAB needs 40 to 60 ms per answer and
Slicer about 45 ms to show it, so about ten updates a second. In automated
tests with the Slicer window in the background, Slicer's redraw sometimes took
half a second, which cut the rate to about two a second. The cause was not
found. If the demo feels slow, look at the status line under the sliders: it
shows MATLAB's time and the whole round trip for every update.

## How the link works

The two programs exchange three files in `live/`.

| File | Written by | Contents |
|---|---|---|
| `request.json` | Slicer | An id, the three slider values, the target position, correction on or off, AI correction on or off |
| `pressure.raw` | MATLAB | 45 × 45 × 76 pressures in kPa, 4-byte floats |
| `result.json` | MATLAB | The same id, where the grid sits in the head, the metrics, the firing delays |

Slicer asks one question at a time. It writes a request, waits until
`result.json` carries the same id, draws, and only then asks again. MATLAB
writes `pressure.raw` before `result.json`, so by the time Slicer sees its
id the pressure file is complete.

The speed comes from superposition. The pressure grid is fixed to the
transducer and travels with it, so each element's contribution to each grid
point never changes. MATLAB works that out once as a matrix E (117,450 grid
points by 256 elements) and every update is a single product, p = E·w, where
w holds the 256 delays and skull losses for the current pose and target. The
grid is finer across the beam (1 mm) than along it (2 mm) because the focus
is about 3 mm wide and 11 mm long.

## If something goes wrong

- "Waiting for MATLAB" never goes away. Look at the black MATLAB window. If it
  shows an error, or the window is gone, run `fus3d_slicer_link` in MATLAB
  yourself to see the message.
- `open_in_slicer.cmd` says it cannot find 3D Slicer. Edit the file and set
  `SLICER_EXE` to the full path of your `Slicer.exe`.
- It says `scene.json` is missing. Run `matlab/focused_ultrasound_3d.m` first.

## Why not MatlabBridge

MatlabBridge is the usual way to call MATLAB from Slicer, and it was the
original plan. In December 2026 the extension catalog had builds of it for
Slicer 5.8 and none for 5.12. Exchanging files needs no extension and no
toolbox, and it is easy to see what is going on: open `live/request.json` in
a text editor while dragging a slider.

## The trained 3D networks (`open_nn3d.cmd`)

Shows what the 3D networks from `ai/train3d.py` predict for one TFUScapes test head.
First write the volumes (no training, about a minute), then double-click `open_nn3d.cmd`:
```
ai\.venv\Scripts\python.exe ai\demo3d_export.py            (a typical test head)
ai\.venv\Scripts\python.exe ai\demo3d_export.py --list     (scores of all 10 test heads)
ai\.venv\Scripts\python.exe ai\demo3d_export.py --sample A00033747_exp_1
```
Top row, all through the k-Wave focus and moving together: k-Wave (the truth),
the network given our linear model, the same network given only the CT, and our
linear model alone. Each field is scaled to its own peak (Inferno colours; below 10 %
is see-through). The corner of each view gives its error against k-Wave. The 3D view
shows the skull (CT above 700 HU), the k-Wave focus as a white mesh and the network's
focus in red, both as the region within 6 dB of the peak. The volumes come from
non-commercial data, so `slicer/data/nn3d/` stays out of git.
