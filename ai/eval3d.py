"""Compare 3D field models against k-Wave on the downloaded TFUScapes test simulations.

No training happens here. Rows of the table it prints:
  free field         our superposition model, skull ignored
  phase screen       our superposition model with a per-source skull time shift and loss
  deeptfus-base      the pretrained DeepTFUS reproduction (masonwang025), run at its own 256^3
  <run name>         any network trained with train3d.py

Run:   python eval3d.py                      (linear models + pretrained baseline)
       python eval3d.py --runs prior_res     (also our trained run ai/runs3d/prior_res)
       python eval3d.py --no-baseline        (skip the pretrained model: it needs about 8 GB of free RAM)

All rows are scored on the same R^3 grid (default 96, i.e. 1.33 mm voxels). The pretrained
model predicts at 256^3 and is then reduced to R^3, and is ALSO scored at its native 256^3.
"""
import argparse
import csv
import json
import time

import numpy as np
import torch

import tfus3d as T


def load_baseline():
    """The pretrained DeepTFUS reproduction. weights_only=True refuses anything in the file
    that is not plain numbers, which is the safe way to open a checkpoint from the internet."""
    import sys
    import yaml
    sys.path.insert(0, str(T.EXT / "deeptfus"))
    from models import build_deeptfus
    folder = T.EXT / "weights" / "deeptfus-base"
    cfg = yaml.safe_load((folder / "config.snapshot.yaml").read_text())
    ck = torch.load(folder / "ckpt_best.pt", map_location="cpu", weights_only=True)
    model = build_deeptfus(**cfg["model"])
    model.load_state_dict({k: v.float() for k, v in ck["model"].items()})       # stored as 16-bit floats; CPUs want 32-bit
    return model.eval()


def load_run(name, device):
    folder = T.HERE / "runs3d" / name
    cfg = json.loads((folder / "config.json").read_text())
    model = T.build_net(cfg)                                    # U-Net or transformer U-Net, from the config
    model.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval(), cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=96, help="common grid for scoring")
    ap.add_argument("--runs", nargs="*", default=[], help="names of train3d.py runs to include")
    ap.add_argument("--ensemble", nargs="*", default=[], help="run names to average into one 'ensemble' row")
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="only the first N test files")
    args = ap.parse_args()
    R = args.res
    device = "cuda" if torch.cuda.is_available() else "cpu"
    files = T.split_files("test")
    if args.limit:
        files = files[: args.limit]
    print("%d test simulations, scored at %d^3 (%.2f mm voxels)" % (len(files), R, 128 / R))

    baseline = None if args.no_baseline else load_baseline()
    runs = {name: load_run(name, device) for name in args.runs}
    members = [load_run(name, device)[0] for name in args.ensemble]
    table = {}                                                                  # row name -> list of per-sample metric dicts
    add = lambda row, m: table.setdefault(row, []).append(m)

    for n, path in enumerate(files, 1):
        t0 = time.time()
        d = T.prepare(path, R, device=device)                                   # cached after the first time
        add("free field (ours, no skull)", T.score(d["ff"], d["p"], R))
        add("phase screen (ours, linear)", T.score(d["ps"], d["p"], R))

        if baseline is not None:
            with np.load(path) as raw:
                ct, pmap, tr = raw["ct"].astype(np.float32), raw["pmap"].astype(np.float32), raw["tr_coords"]
            stride = max(1, len(tr) // 512)
            tr_n = torch.from_numpy((tr[::stride][:512].astype(np.float32) / 255.0) * 2 - 1)[None]
            ct_n = torch.from_numpy(np.clip(ct / 2000.0, 0, 1.5))[None, None]
            with torch.no_grad():
                pred = baseline(ct_n, tr_n)[0, 0].numpy()
            add("deeptfus-base at 256^3 (native)", T.score(pred, T.log_norm(pmap), 256))
            # Reduce the prediction the same way the target was reduced: back to pressure, shrink, normalise again.
            add("deeptfus-base (pretrained)", T.score(T.log_norm(T.resize(np.expm1(np.clip(pred, 0, None)), R)), d["p"], R))

        for name, (model, cfg) in runs.items():
            if cfg["res"] != R:
                raise SystemExit("run %s was trained at %d^3; use --res %d" % (name, cfg["res"], cfg["res"]))
            batch = {k: torch.from_numpy(d[k])[None, None].to(device) for k in T.INPUT_CHOICES}
            with torch.no_grad():
                pred = model(batch)[0, 0].float().cpu().numpy()
            add(name + " (ours, trained)", T.score(pred, d["p"], R))
        if members:
            batch = {k: torch.from_numpy(d[k])[None, None].to(device) for k in T.INPUT_CHOICES}
            with torch.no_grad():                               # average of the members' predictions
                pred = np.mean([m(batch)[0, 0].float().cpu().numpy() for m in members], axis=0)
            add("ensemble of %d (ours)" % len(members), T.score(pred, d["p"], R))
        print("  %2d/%d %s  %.0f s" % (n, len(files), T.sample_id(path), time.time() - t0), flush=True)

    print("\nMedian over %d test simulations (lower is better, except IoU):" % len(files))
    print("%-34s %8s %10s %9s %9s %8s" % ("model", "rel L2", "focus mm", "peak err", "p@focus", "IoU"))
    out = T.HERE / "runs3d"
    out.mkdir(exist_ok=True)
    with open(out / "comparison.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "n"] + list(T.KEYS))
        for row, rows in table.items():
            s = T.summarise(rows)
            print("%-34s %8.3f %10.2f %9.3f %9.3f %8.3f" % ((row,) + tuple(s[k] for k in T.KEYS)))
            w.writerow([row, len(rows)] + [round(s[k], 4) for k in T.KEYS])
    print("Saved", out / "comparison.csv")


if __name__ == "__main__":
    main()
