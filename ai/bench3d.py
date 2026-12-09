"""Benchmark every 3D model on the TFUScapes test heads: accuracy with uncertainty, head-to-head, speed.

No training. Run it after train3d.py runs exist:
    python bench3d.py                     (all models found in runs3d/, GPU if free)
    python bench3d.py --limit 2 --cpu     (quick code check)

Three parts:
1. Accuracy. For every model and every test head, the DeepTFUS metrics against k-Wave. Reported as the
   median and a 95% bootstrap interval (resample the heads 2000 times and see how much the median moves).
   With few heads the interval is wide; that is the honest message, not a flaw of the script.
2. Head-to-head. For pairs of models: on how many heads does A have the lower error than B?
   A sign test then gives the chance of a split at least that lopsided if A and B were equally good.
3. Speed. Time to produce one field (after warm-up, GPU synchronised), and the GPU memory it needs.
   k-Wave's own run time is not measured here.

Saves runs3d/bench_per_head.csv (every number), runs3d/bench_summary.csv and prints the tables.
"""
import argparse
import csv
import math
import time

import numpy as np
import torch

import tfus3d as T
from eval3d import load_baseline, load_run

R = 96
MAIN = ("relative_l2", "focal_position_error_mm", "focal_pressure_error", "focal_iou_fwhm")
LOWER_IS_BETTER = {"relative_l2": True, "focal_position_error_mm": True, "focal_pressure_error": True, "focal_iou_fwhm": False}


def bootstrap_ci(values, n=2000, seed=0):
    """95% interval for the median: pick len(values) heads with replacement, take the median, repeat."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    meds = np.median(v[rng.integers(0, len(v), size=(n, len(v)))], axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def sign_test(wins, losses):
    """Two-sided sign test: chance of a split this uneven or more if each head were a coin flip."""
    n, k = wins + losses, max(wins, losses)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def timed(fn, device, repeats=5):
    """Seconds per call after one warm-up call; waits for the GPU so the time is real."""
    fn()
    if device == "cuda":
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(repeats):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    mem = torch.cuda.max_memory_allocated() / 1e6 if device == "cuda" else float("nan")
    return (time.time() - t0) / repeats, mem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--no-baseline", action="store_true", help="skip the pretrained DeepTFUS (slow on CPU)")
    args = ap.parse_args()
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"

    # ---- which models exist
    singles = [n for n in ("ct_mask", "prior_res", "prior_res_gan", "tx_scratch", "tx_jepa", "longconv", "ebt") if (T.HERE / "runs3d" / n / "best.pt").exists()]
    members = [n for n in ["prior_res"] + ["prior_res_s%d" % s for s in range(2, 6)]
               if (T.HERE / "runs3d" / n / "best.pt").exists()]
    nets = {n: load_run(n, device)[0] for n in sorted(set(singles + members))}
    baseline = None if args.no_baseline else load_baseline().to(device)
    print("Device %s | networks: %s | ensemble of %d | DeepTFUS: %s" % (
        device, ", ".join(nets), len(members), "yes" if baseline is not None else "skipped"))

    files = T.split_files("test")[: args.limit or None]
    per_head = []                                                    # one row per (model, head)
    for path in files:
        d = T.prepare(path, R)
        batch = {k: torch.from_numpy(d[k])[None, None].to(device) for k in T.INPUT_CHOICES}
        preds = {"Linear model, skull ignored": d["ff"], "Linear model, phase screen": d["ps"]}
        with torch.no_grad():
            out = {n: net(batch)[0, 0].float().cpu().numpy() for n, net in nets.items()}
        names = {"ct_mask": "U-Net, CT only", "prior_res": "U-Net + linear model", "prior_res_gan": "cGAN + linear model",
                 "tx_scratch": "Transformer U-Net + linear", "tx_jepa": "Transformer U-Net + linear, JEPA-pretrained",
                 "longconv": "Long-conv U-Net + linear",
                 "ebt": "Energy-based transformer"}
        for n in singles:
            preds[names[n]] = out[n]
        if len(members) > 1:
            preds["Ensemble of %d (U-Net + linear)" % len(members)] = np.mean([out[m] for m in members], axis=0)
        rows = {m: T.score(p, d["p"], R) for m, p in preds.items()}
        if baseline is not None:                                     # DeepTFUS at its own 256^3 grid, as published
            with np.load(path) as raw:
                ct, pmap, tr = raw["ct"].astype(np.float32), raw["pmap"].astype(np.float32), raw["tr_coords"]
            stride = max(1, len(tr) // 512)
            tr_n = torch.from_numpy((tr[::stride][:512].astype(np.float32) / 255.0) * 2 - 1)[None].to(device)
            ct_n = torch.from_numpy(np.clip(ct / 2000.0, 0, 1.5))[None, None].to(device)
            with torch.no_grad():
                pb = baseline(ct_n, tr_n)[0, 0].float().cpu().numpy()
            rows["DeepTFUS pretrained (256^3)"] = T.score(pb, T.log_norm(pmap), 256)
        for m, s in rows.items():
            per_head.append(dict(model=m, head=T.sample_id(path), **{k: float(s[k]) for k in MAIN}))
        print("  scored", T.sample_id(path), flush=True)

    models = list(dict.fromkeys(r["model"] for r in per_head))
    get = lambda m, k: [r[k] for r in per_head if r["model"] == m]

    # ---- 1. accuracy with intervals
    print("\nAccuracy on %d test heads: median [95%% bootstrap interval]" % len(files))
    print("%-34s %-22s %-22s %-22s %-22s" % ("model", "relative L2", "focus error (mm)", "pressure err @focus", "focal IoU"))
    summary = []
    for m in models:
        cells, row = [], {"model": m}
        for k in MAIN:
            med = float(np.median(get(m, k))); lo, hi = bootstrap_ci(get(m, k))
            cells.append("%.3f [%.3f, %.3f]" % (med, lo, hi))
            row.update({k: round(med, 4), k + "_lo": round(lo, 4), k + "_hi": round(hi, 4)})
        summary.append(row)
        print("%-34s %-22s %-22s %-22s %-22s" % ((m,) + tuple(cells)))

    # ---- 2. head-to-head on relative L2 and focus error
    best = "U-Net + linear model"
    print("\nHead-to-head: wins / losses for the row model against each other model (p = sign test)")
    for k in ("relative_l2", "focal_position_error_mm"):
        print("  metric:", k)
        for a in models:
            if a == best or best not in models:
                continue
            wa, wb = np.array(get(best, k)), np.array(get(a, k))
            better = wa < wb if LOWER_IS_BETTER[k] else wa > wb
            worse = wa > wb if LOWER_IS_BETTER[k] else wa < wb
            print("    %-24s vs %-34s %2d wins, %2d losses   p = %.3f" % (best, a, better.sum(), worse.sum(),
                                                                       sign_test(int(better.sum()), int(worse.sum()))))

    # ---- 3. speed
    print("\nSpeed per field on %s (after warm-up)" % device)
    d = T.prepare(files[0], R)
    batch = {k: torch.from_numpy(d[k])[None, None].to(device) for k in T.INPUT_CHOICES}
    with np.load(files[0]) as raw:
        ct, tr = raw["ct"].astype(np.float32), raw["tr_coords"]
    speed = []
    with torch.no_grad():
        t, mem = timed(lambda: T.linear_model(ct, tr, R, device=device), device, repeats=2)
        speed.append(("Linear model (both fields)", t, mem))
        for n, net in nets.items():
            t, mem = timed(lambda: net(batch), device)
            speed.append(("network " + n, t, mem))
        if baseline is not None:
            stride = max(1, len(tr) // 512)
            tr_n = torch.from_numpy((tr[::stride][:512].astype(np.float32) / 255.0) * 2 - 1)[None].to(device)
            ct_n = torch.from_numpy(np.clip(ct / 2000.0, 0, 1.5))[None, None].to(device)
            t, mem = timed(lambda: baseline(ct_n, tr_n), device, repeats=2)
            speed.append(("DeepTFUS pretrained (256^3)", t, mem))
    for name, t, mem in speed:
        print("  %-34s %8.1f ms   peak GPU %s" % (name, 1000 * t, "-" if math.isnan(mem) else "%.0f MB" % mem))
    print("  (A U-Net row is the network only; with the linear-model inputs add the first row.)")

    out = T.HERE / "runs3d"
    with open(out / "bench_per_head.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_head[0])); w.writeheader(); w.writerows(per_head)
    with open(out / "bench_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
        f.write("\nspeed,seconds_per_field,peak_gpu_MB\n")
        for name, t, mem in speed:
            f.write("%s,%.4f,%.0f\n" % (name, t, mem if not math.isnan(mem) else -1))
    print("\nSaved", out / "bench_per_head.csv", "and", out / "bench_summary.csv")


if __name__ == "__main__":
    main()
