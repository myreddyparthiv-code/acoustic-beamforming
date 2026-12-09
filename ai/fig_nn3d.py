"""Figure for the report: the trained 3D networks on one TFUScapes test head, next to k-Wave.

No training: it runs the saved networks (ai/runs3d/prior_res, ct_mask) once.
    python fig_nn3d.py                       (same typical test head as demo3d_export.py)
    python fig_nn3d.py --sample A00033747_exp_1
Saves figures/nn3d_compare.png. Data: TFUScapes (Srivastav et al. 2025, CC BY-NC); cite it with the figure.
"""
import argparse

import matplotlib
matplotlib.use("Agg")                       # draw straight to a file; no window needed
import matplotlib.pyplot as plt
import numpy as np
import torch

import tfus3d as T
from demo3d_export import MODELS, R, relative_pressure
from eval3d import load_run

PANELS = [("kwave", "A  k-Wave (truth)"), ("nn_physics", "B  Network + our physics"),
          ("nn_ct_only", "C  Network, CT only"), ("linear", "D  Our linear model alone")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="A00033747_exp_0")
    args = ap.parse_args()
    path = [p for p in T.split_files("test") if T.sample_id(p) == args.sample][0]
    d = T.prepare(path, R)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch = {k: torch.from_numpy(d[k])[None, None].to(device) for k in T.INPUT_CHOICES}
    fields = {"kwave": d["p"], "linear": d["ps"]}
    with torch.no_grad():
        for f, run in MODELS.items():
            fields[f] = load_run(run, device)[0](batch)[0, 0].float().cpu().numpy()
    scores = {k: T.score(v, d["p"], R) for k, v in fields.items() if k != "kwave"}

    k = int(np.unravel_index(int(np.argmax(d["p"])), d["p"].shape)[2])          # slice through the k-Wave focus
    vox = 0.5 * 256 / R
    extent = [0, R * vox, 0, R * vox]                                           # millimetres
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.0))
    for ax, (key, title) in zip(axes, PANELS):
        ax.imshow(d["ct"][:, :, k].T * 2000, cmap="gray", vmin=-400, vmax=1600, origin="lower", extent=extent)
        p = relative_pressure(fields[key])[:, :, k].T
        ax.imshow(np.ma.masked_less(p, 0.1), cmap="inferno", vmin=0, vmax=1, origin="lower", extent=extent, alpha=0.9)
        sub = "" if key == "kwave" else "\nerror %.2f, focus off %.1f mm" % (
            scores[key]["relative_l2"], scores[key]["focal_position_error_mm"])
        ax.set_title(title + sub, fontsize=9, loc="left")
        ax.set_xticks([]); ax.set_yticks([])
    axes[0].plot([5, 25], [5, 5], color="white", lw=2); axes[0].text(15, 8, "20 mm", color="white", ha="center", fontsize=8)
    fig.tight_layout()
    out = T.HERE.parent / "figures" / "nn3d_compare.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print("Saved", out, {k: round(v["relative_l2"], 3) for k, v in scores.items()})


if __name__ == "__main__":
    main()
