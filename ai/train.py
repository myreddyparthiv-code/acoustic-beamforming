"""Train a skull-correction network in PyTorch and try out different designs.

The data come from MATLAB (matlab/ai_export_dataset.m). Each row is one ray from
an element to the target; the network learns that ray's skull time shift.

Run (laptop, Colab or a cloud machine, the script picks the GPU by itself):
    python train.py                                   # the same design as the MATLAB network
    python train.py --name wide --width 512 --depth 4
    python train.py --name res --arch resmlp --act gelu --epochs 80
    python train.py --help                            # every knob

Needs:  pip install torch numpy matplotlib
  torch      builds and trains the network: nn.Linear is one layer, loss.backward() works out
             how to change every weight, the optimizer then changes them.
  numpy      reads the data file into one big array.
  matplotlib draws the training curve (optional: without it the picture is skipped).

Each run writes a folder  runs/<name>/  with
    model.json    the weights, readable by MATLAB (matlab/ai_import_network.m)
    metrics.json  the settings and the test results
    curve.png     training and validation error per epoch
and adds one line to  runs/results.csv , so designs can be compared side by side.
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent          # the ai/ folder, wherever the project lives


# ---------------------------------------------------------------- data
def load_data(folder):
    """Read the MATLAB export. Returns (rays as an array [set-ups, 256, 8], the json description)."""
    meta = json.loads((folder / "skull_rays.json").read_text())
    rays = np.fromfile(folder / meta["file"], dtype="<f4")           # "<f4" = little-endian 4-byte floats
    rays = rays.reshape(meta["n_setups"], meta["rays_per_setup"], meta["n_columns"])
    return rays, meta


def features(rays, freqs):
    """What the network sees for each ray. The same recipe as matlab/functions/fus3d_ai_features.m.

    Six base numbers: the unit direction from target to element, and the target position in
    units of 5 cm. Then sines and cosines of those at a few frequencies ("Fourier features"),
    which help a small network fit fine detail.
    """
    el, target = rays[..., 0:3], rays[..., 3:6]
    v = el - target
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    base = np.concatenate([v, target / 0.05], axis=-1)
    parts = [base]
    for f in freqs:
        parts += [np.sin(np.pi * f * base), np.cos(np.pi * f * base)]
    return np.concatenate(parts, axis=-1).astype(np.float32)


# ---------------------------------------------------------------- networks
ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU, "silu": nn.SiLU}


class MLP(nn.Module):
    """Plain stack: input -> [Linear, activation] x depth -> Linear -> one number."""

    def __init__(self, n_in, width, depth, act):
        super().__init__()
        sizes = [n_in] + [width] * depth
        self.hidden = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        self.out = nn.Linear(width, 1)
        self.act = ACTIVATIONS[act]()

    def forward(self, x):
        for layer in self.hidden:
            x = self.act(layer(x))
        return self.out(x)


class ResMLP(nn.Module):
    """Like MLP, but every hidden layer after the first ADDS its result to its input
    (a "residual" or "skip" connection). That makes deep stacks easier to train."""

    def __init__(self, n_in, width, depth, act):
        super().__init__()
        self.first = nn.Linear(n_in, width)
        self.blocks = nn.ModuleList(nn.Linear(width, width) for _ in range(depth - 1))
        self.out = nn.Linear(width, 1)
        self.act = ACTIVATIONS[act]()

    def forward(self, x):
        x = self.act(self.first(x))
        for layer in self.blocks:
            x = x + self.act(layer(x))
        return self.out(x)


def export_json(model, args, t_mean, t_scale, path):
    """Save the weights as plain lists, so MATLAB can rebuild the network with a few matrix products."""
    if args.arch == "mlp":
        layers = list(model.hidden)
    else:
        layers = [model.first] + list(model.blocks)
    as_list = lambda t: t.detach().cpu().numpy().astype(float).tolist()    # tensor -> nested Python lists
    out = {
        "arch": args.arch, "act": args.act, "freqs": args.freqs,
        "t_mean_s": t_mean * 1e-6, "t_scale_s": t_scale * 1e-6,           # MATLAB works in seconds
        "hidden": [{"W": as_list(l.weight), "b": as_list(l.bias)} for l in layers],
        "out": {"W": as_list(model.out.weight), "b": as_list(model.out.bias)},
        "note": "Skull time-shift network trained by ai/train.py on the 3D model (one skull).",
    }
    path.write_text(json.dumps(out))


# ---------------------------------------------------------------- scoring
def score(pred_us, rays, f0):
    """How good are predicted time shifts? Works on whole set-ups: arrays of shape [set-ups, 256].

    Returns phase error per ray (degrees), and for every set-up the pressure at the target as a
    fraction of what the exact correction gives: with these predictions, and with no correction.
    The sum below is the delay-and-sum idea itself: each element adds an arrow of length `weight`;
    a timing error of dt turns the arrow by 2*pi*f0*dt, and arrows that point apart add up to less.
    """
    true_us, weight = rays[..., 6], rays[..., 7]
    w = 2 * np.pi * f0 * 1e-6                                        # radians per microsecond
    err = w * (pred_us - true_us)
    err_deg = np.degrees((err + np.pi) % (2 * np.pi) - np.pi)        # wrapped to -180..180
    best = weight.sum(axis=1)
    frac_net = np.abs((weight * np.exp(1j * err)).sum(axis=1)) / best
    frac_none = np.abs((weight * np.exp(1j * w * true_us)).sum(axis=1)) / best
    return err_deg, frac_net, frac_none


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Train a skull-correction network. All settings have defaults.")
    ap.add_argument("--name", default="baseline", help="folder name under runs/ for this experiment")
    ap.add_argument("--arch", default="mlp", choices=["mlp", "resmlp"], help="plain stack, or one with skip connections")
    ap.add_argument("--width", type=int, default=256, help="units per hidden layer")
    ap.add_argument("--depth", type=int, default=3, help="number of hidden layers")
    ap.add_argument("--act", default="relu", choices=sorted(ACTIVATIONS), help="the bend between layers")
    ap.add_argument("--freqs", type=float, nargs="*", default=[1, 2, 4], help="Fourier-feature frequencies (none = raw six inputs)")
    ap.add_argument("--epochs", type=int, default=60, help="passes over the training data")
    ap.add_argument("--batch", type=int, default=2048, help="rays per training step")
    ap.add_argument("--lr", type=float, default=2e-3, help="starting step size")
    ap.add_argument("--train-setups", type=int, default=0, help="use only this many training set-ups (0 = all); shows how much data is needed")
    ap.add_argument("--data", default=str(HERE / "data"), help="folder with skull_rays.bin and skull_rays.json")
    ap.add_argument("--seed", type=int, default=1, help="random seed, for repeatable runs")
    ap.add_argument("--cpu", action="store_true", help="do not use the GPU even if there is one")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print("Device:", device, "(" + torch.cuda.get_device_name(0) + ")" if device.type == "cuda" else "")

    # ---- data, split by set-up so every test geometry is new to the network
    rays, meta = load_data(Path(args.data))
    v0, v1 = meta["val_setups"]; s0, s1 = meta["test_setups"]
    idx = np.arange(meta["n_setups"])
    is_val, is_test = (idx >= v0) & (idx <= v1), (idx >= s0) & (idx <= s1)
    train_idx = idx[~is_val & ~is_test]
    if args.train_setups:
        train_idx = train_idx[: args.train_setups]
    X = features(rays, args.freqs)
    y = rays[..., 6]                                                  # skull time shift, microseconds
    t_mean, t_scale = float(y[train_idx].mean()), float(y[train_idx].std())
    to_dev = lambda a: torch.from_numpy(a.reshape(-1, a.shape[-1]) if a.ndim == 3 else a.reshape(-1, 1)).to(device)
    # Networks train best on numbers of size about 1, so the times are scaled; undone again in predict().
    Xtr, ytr = to_dev(X[train_idx]), to_dev((y[train_idx] - t_mean) / t_scale)
    Xva, yva = to_dev(X[is_val]), to_dev((y[is_val] - t_mean) / t_scale)
    print("Training on %d set-ups (%d rays), validating on %d, testing on %d" % (
        len(train_idx), len(Xtr), is_val.sum(), is_test.sum()))

    # ---- network, optimizer, step-size schedule
    Net = MLP if args.arch == "mlp" else ResMLP
    model = Net(X.shape[-1], args.width, args.depth, args.act).to(device)
    n_weights = sum(p.numel() for p in model.parameters())
    print("Network: %s, %d inputs, %d x %d, %s, %d weights" % (args.arch, X.shape[-1], args.depth, args.width, args.act, n_weights))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)   # step size glides down to 0
    loss_fn = nn.MSELoss()                                            # mean squared error between guess and truth

    # ---- training loop
    history = []
    t_start = time.time()
    n = len(Xtr)
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(n, device=device)                      # a fresh shuffle every epoch
        total = 0.0
        for k in range(0, n, args.batch):
            pick = order[k:k + args.batch]
            loss = loss_fn(model(Xtr[pick]), ytr[pick])
            optimizer.zero_grad()                                     # forget the last step's gradients
            loss.backward()                                           # how should each weight change?
            optimizer.step()                                          # change them
            total += loss.item() * len(pick)
        schedule.step()
        model.eval()
        with torch.no_grad():                                         # no gradients needed when only measuring
            val = loss_fn(model(Xva), yva).item()
        history.append((epoch, total / n, val))
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print("epoch %3d  train %.4f  val %.4f  (%.0f s)" % (epoch, total / n, val, time.time() - t_start))
    train_s = time.time() - t_start

    # ---- test on set-ups never used above
    def predict(Xa):
        with torch.no_grad():
            out = model(torch.from_numpy(Xa.reshape(-1, Xa.shape[-1])).to(device)).cpu().numpy()
        return out.reshape(Xa.shape[:-1]) * t_scale + t_mean          # back to microseconds

    err_deg, frac_net, frac_none = score(predict(X[is_test]), rays[is_test], meta["f0_Hz"])
    results = {
        "name": args.name, "arch": args.arch, "width": args.width, "depth": args.depth, "act": args.act,
        "freqs": " ".join(str(f) for f in args.freqs), "epochs": args.epochs, "train_setups": len(train_idx),
        "weights": n_weights, "device": device.type, "train_seconds": round(train_s, 1),
        "val_loss": round(history[-1][2], 5),
        "phase_rms_deg": round(float(np.sqrt((err_deg ** 2).mean())), 2),
        "phase_p95_deg": round(float(np.percentile(np.abs(err_deg), 95)), 2),
        "pressure_median": round(float(np.median(frac_net)), 4),
        "pressure_worst": round(float(frac_net.min()), 4),
        "pressure_median_no_correction": round(float(np.median(frac_none)), 4),
    }
    print("\nTest on %d unseen set-ups:" % is_test.sum())
    print("  phase error       %.1f deg rms, 95 %% of rays within %.1f deg" % (results["phase_rms_deg"], results["phase_p95_deg"]))
    print("  pressure at target, fraction of the exact correction: median %.3f, worst %.3f  (no correction: median %.3f)" % (
        results["pressure_median"], results["pressure_worst"], results["pressure_median_no_correction"]))

    # ---- save
    out = HERE / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    export_json(model, args, t_mean, t_scale, out / "model.json")
    (out / "metrics.json").write_text(json.dumps({**results, "history": history}, indent=1))   # ** merges two dicts
    table = HERE / "runs" / "results.csv"
    new = not table.exists()
    with open(table, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results))
        if new:
            writer.writeheader()
        writer.writerow(results)
    try:
        import matplotlib
        matplotlib.use("Agg")                                         # draw straight to a file; no window needed
        import matplotlib.pyplot as plt
        ep, tr, va = zip(*history)                                    # turns a list of triples into three lists
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.semilogy(ep, tr, label="training"); ax.semilogy(ep, va, label="validation")
        ax.set_xlabel("epoch"); ax.set_ylabel("mean squared error (scaled)"); ax.set_title(args.name); ax.legend(); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(out / "curve.png", dpi=150); plt.close(fig)
    except ImportError:
        print("(matplotlib not installed: no curve.png)")
    print("Saved", out, "and added a line to", table)


if __name__ == "__main__":
    main()
