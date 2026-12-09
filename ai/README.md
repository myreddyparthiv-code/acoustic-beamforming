# AI playground: try network designs for the skull correction

MATLAB owns the physics and makes the training data. Python (PyTorch) trains
the network, because the same script then runs on the laptop, on Google Colab
and on a cloud machine. The trained network goes back into MATLAB and into the
3D Slicer demo.

```
MATLAB  ai_export_dataset      ->  ai/data/skull_rays.bin        (simulated rays)
Python  ai/train.py            ->  ai/runs/<name>/model.json     (trained network + scores)
MATLAB  ai_import_network      ->  matlab/data/skull_net_<name>.mat, tested in the full 3D model
MATLAB  fus3d_slicer_link(net_file="data/skull_net_<name>.mat")  ->  "AI correction" box in Slicer
```

## The loop, step by step

1. **Make data** (MATLAB, from the `matlab/` folder). 4000 set-ups take 40 s and 33 MB.
   ```
   ai_export_dataset(4000)
   ```
2. **Train** (terminal in the `ai/` folder). Each run gets a name.
   ```
   train.cmd --name baseline
   train.cmd --name wide --width 512 --depth 4 --act gelu
   train.cmd --name res --arch resmlp --depth 6 --act gelu
   train.cmd --name no_fourier --freqs
   train.cmd --help
   ```
   Double-clicking `train.cmd` runs the default network.
3. **Compare.** Every run adds a line to `runs/results.csv` (opens in Excel).
   The column to watch is `pressure_median`: the pressure at the target with
   the network's delays, as a fraction of what the exact correction gives, on
   200 set-ups the network never saw. `pressure_worst` is the worst of the 200.
4. **Bring the best one home** (MATLAB):
   ```
   ai_import_network("res")
   ```
   This re-tests it in the full 3D model and saves it for the Slicer demo.

## What you can change

| Knob | Meaning |
|---|---|
| `--arch mlp` / `resmlp` | plain stack of layers, or one where each layer adds to its input (skip connections) |
| `--width`, `--depth` | units per layer, number of layers |
| `--act relu / gelu / silu / tanh` | the bend between layers |
| `--freqs 1 2 4` | Fourier-feature frequencies. `--freqs` alone = none (raw six inputs) |
| `--epochs`, `--batch`, `--lr` | how long and how fast to train |
| `--train-setups 500` | train on less data, to see how much is needed |

To try a design that is not a stack of layers, add a class next to `MLP` and
`ResMLP` in `train.py`. `export_json` and `matlab/functions/fus3d_ai_predict.m`
would then need the same forward pass written out.

## First results (RTX 3050 laptop, 60 epochs)

| Run | Training set-ups | Time | Phase error (rms) | Pressure, median | Pressure, worst |
|---|---|---|---|---|---|
| `same_data_as_matlab` (3×256 relu) | 1200 | 38 s | 16.9° | 0.973 | 0.840 |
| `baseline` (3×256 relu) | 3700 | 123 s | 14.1° | 0.980 | 0.911 |
| `res_gelu_6x256` | 3700 | 204 s | 13.9° | 0.981 | 0.927 |
| no correction | | | | 0.644 | |

The first row repeats the MATLAB training (16.7°, 0.975, 0.839 there), so the
two toolchains agree. More data helped more than a bigger network, mostly in
the worst case. Imported into MATLAB and run through the full model on 40
unseen set-ups, `baseline` and `res_gelu_6x256` both gave a median of 0.982.

## Where to run

**Laptop (RTX 3050, 6 GB).** Enough for everything in this folder: a run takes
1 to 4 minutes and uses a few hundred MB of GPU memory. `train.cmd` looks for
PyTorch in `ai\.venv`, then at the path in `ai\python_path.txt`, then plain
`python`. On the laptop this was built on, `python_path.txt` points at a
PyTorch that was already installed. On another PC run `setup_env.cmd` once
(2.5 GB download).

**Google Colab.** Open `colab_train.ipynb` at colab.research.google.com
(File > Upload notebook), choose the T4 GPU runtime and run the cells. It asks
for `train.py` and the two data files, runs a list of designs, shows the
results table and downloads `runs.zip`. The GitHub repository is private, so
the notebook takes uploads and does not clone it. Useful when the laptop is
busy or for a long list of experiments. For networks this small the T4 is not
much faster than the laptop.

**Cloud credits.** Not needed for this network. They become worth it for the
next step on the roadmap: 3D k-Wave runs on the whole skull and a network
trained on those fields, which need more GPU memory than 6 GB and hours of
compute. `train.py` runs unchanged on any Linux GPU machine:
```
pip install torch numpy matplotlib
python train.py --name cloud_test
```
Before spending credits: check that the student subscription is allowed to
start GPU machines at all (many start with a GPU quota of zero and need a
request), pick the cheapest single-GPU size, and shut the machine down when
the run ends, since a stopped-but-not-deleted disk still costs a little.

## 3D field models: comparison with published work

The network above predicts 256 time shifts. Published models predict the whole
3D pressure field from a CT. This part puts our code on the same public data
(TFUScapes: k-Wave simulations of a 500 kHz bowl through 125 skulls) and the
same metrics as DeepTFUS, so results can sit in one table.

| File | What it does |
|---|---|
| `download_external.py` | Fetches the pretrained DeepTFUS reproduction, TUSNet and 10 test simulations into `ai/external/` (2.2 GB). `--train N --val N` adds training simulations, about 90 MB each. |
| `tfus3d.py` | Our linear model moved onto their geometry, a compact 3D U-Net, the DeepTFUS loss and metrics. |
| `eval3d.py` | Scores every model against k-Wave on the test simulations. No training. |
| `train3d.py` | Trains our 3D network, with or without our linear model as an extra input. |

Run these with `ai\.venv\Scripts\python.exe`. That environment reuses the
PyTorch already on the laptop through one `.pth` file and adds scipy and pyyaml.

First comparison, 10 test simulations from 5 skulls, medians, nothing trained by us:

| Model | Relative L2 | Focus position error | Pressure error at the true focus | Focal overlap (IoU) |
|---|---|---|---|---|
| Our superposition model, skull ignored | 0.593 | 6.9 mm | 0.244 | 0.303 |
| Our superposition model + per-source skull shift | 0.599 | 4.0 mm | 0.058 | 0.623 |
| DeepTFUS reproduction, pretrained, at its own 256³ | 0.410 | 4.5 mm | 0.567 | 0.110 |
| Same, reduced to 96³ | 0.513 | 7.0 mm | 0.429 | 0.111 |

Our rows and the last row are scored on a 96³ grid (1.33 mm voxels). The
pretrained model is better over the whole volume (relative L2); our linear
model is better at the focus itself. Ten samples is too few to call that
settled, and the pretrained model's own page reports that it did not reach
the paper's focus accuracy. On its full 597-sample test set it scored 0.384
relative L2, close to the 0.410 seen here, so it is loaded correctly.

### Trained results (96³, 255 training simulations, 60 epochs, RTX 3050)

Same 10 test simulations and metrics as above, medians:

| Model | Relative L2 | Focus position error | Pressure error at the true focus | Focal overlap (IoU) | Training time |
|---|---|---|---|---|---|
| `prior_res`: CT + our linear model, learns only the correction | **0.222** | **1.9 mm** | 0.057 | **0.697** | 81 min |
| `ct_mask`: CT only | 0.347 | 3.6 mm | 0.426 | 0.236 | 81 min |
| Our linear model alone (from the table above) | 0.599 | 4.0 mm | 0.058 | 0.624 | none |
| DeepTFUS reproduction at its own 256³ (above) | 0.410 | 4.5 mm | 0.567 | 0.110 | 9 h on an H100 (their figure) |

Giving the network our physics model helped on every measure: rel-L2 0.222
against 0.347 for the same network without it. It also beat the pretrained
DeepTFUS reproduction, but the comparison is not even: ours is scored at
96³ (1.33 mm voxels) and theirs at 256³ (0.5 mm), and 10 test simulations
from 5 skulls is a small sample. The trained weights stay out of git, since
the training data's licence (CC BY-NC-ND) does not allow sharing what is made
from it; `train3d_both.cmd` rebuilds them in about 3 hours.

TUSNet (2D) is downloaded but not run yet: its loader needs more libraries.

The experiment this sets up: train `train3d.py` three ways (CT only, CT plus
our linear model as input, and "learn only the correction to our linear
model") and see whether the physics prior helps. `train3d_both.cmd` runs the
last two at 96³ and then scores them. Measured on the RTX 3050: 0.59 s per
training step and 3.1 GB of GPU memory, so about 1.5 hours per network and 3
hours for both. Close other GPU programs first (Laya leaves only about 2 GB free).

### Two upgrades: an ensemble and a conditional GAN

| File | What it does |
|---|---|
| `train3d.py --gan` | Conditional GAN (pix2pix style, in 3D): the U-Net is also trained to fool a small patch critic (`PatchCritic3D` in `tfus3d.py`, 171,000 weights) that tells k-Wave fields from predicted ones. Aim: sharper focal spots. 0.65 s per step at 96³, 3.1 GB of GPU memory. |
| `train3d.py --seed N` | The same network from a different random start. Five of them form an ensemble. |
| `eval3d.py --ensemble a b c` | Adds a row for the average of several networks. |
| `decide3d.py` | The decision box. GO if the predicted peak is within 2 mm of the target and not in bone, otherwise RE-AIM; UNSURE (ask for k-Wave) when the ensemble members' peaks are more than 2 mm apart. Scored against the same rule applied to k-Wave, on the validation and test heads. |
| `train3d_gan.cmd`, `train3d_ensemble.cmd` | Double-click launchers (about 1.5 h and 5.5 h). |

The target is the bowl's geometric focus. In TFUScapes the k-Wave peak is often several
millimetres from it, so k-Wave itself says RE-AIM for most heads with a 2 mm tolerance; try
`decide3d.py --tol-mm 4` to see how the answer depends on that choice.

## Honest limits

The data come from our own model of one skull. A network that scores 0.98
here has learned that model. It has not been tested on another head or against
measurements. Python's score adds up 256 arrows at the target; the full 3D
model in `ai_import_network` is the check on that shortcut.

`ai/data/` and `ai/runs/` are not in git (they are rebuilt by steps 1 and 2).
