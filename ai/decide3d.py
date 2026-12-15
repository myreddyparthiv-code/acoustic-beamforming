"""The decision box: turn predicted 3D fields into GO / RE-AIM / UNSURE, and check it against k-Wave.

No training here. It runs networks already saved by train3d.py.

    python decide3d.py                                   (members: prior_res + any prior_res_s2..s5 that exist)
    python decide3d.py --members prior_res prior_res_s2 prior_res_s3
    python decide3d.py --tol-mm 3 --unsure-mm 2

How it decides, for each head:
  target      = the bowl's geometric focus (centre of the sphere through the transducer surface)
  GO          = predicted peak lies within --tol-mm of the target AND not inside bone (CT < 300 HU)
  RE-AIM      = otherwise
  UNSURE      = the ensemble members disagree: their peaks lie more than --unsure-mm (rms) from the
                ensemble's peak. Then the box asks for a k-Wave run instead of answering.
  The "right answer" is the same GO / RE-AIM rule applied to the k-Wave field.
With one member there is no disagreement to measure, so nothing is ever UNSURE.

Prints, for the validation and test heads: decision accuracy against k-Wave, how many were UNSURE,
the ensemble's field scores next to each member's, and whether disagreement tracks real error.
Saves runs3d/decisions.csv.
"""
import argparse
import csv

import numpy as np
import torch

import tfus3d as T
from demo3d_export import relative_pressure
from eval3d import load_run

R = 96
VOX = 0.5 * 256 / R                     # mm per voxel at R^3


def peak_ijk(field):
    return np.array(np.unravel_index(int(np.argmax(field)), field.shape), dtype=float)


def decide(field, target, ct, tol_mm):
    """GO if the peak is within tol of the target and not inside bone."""
    pk = peak_ijk(field)
    off = float(np.linalg.norm(pk - target)) * VOX
    in_bone = ct[tuple(pk.astype(int))] * 2000.0 > 300          # cached CT is HU / 2000
    return ("GO" if off <= tol_mm and not in_bone else "RE-AIM"), off, bool(in_bone)


def _ranks(x):
    """Ranks 0..n-1, with tied values sharing their average rank. Focus errors are voxel-quantised,
    so ties (e.g. several heads at exactly 0 mm) are common; breaking them arbitrarily inflates the result."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x)); r[order] = np.arange(len(x))
    for v in np.unique(x):                      # give every group of equal values the mean of its ranks
        tie = x == v
        r[tie] = r[tie].mean()
    return r


def spearman(a, b):
    """Spearman rank correlation with ties handled, written out so no extra library is needed."""
    return float(np.corrcoef(_ranks(a), _ranks(b))[0, 1]) if len(a) > 2 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="*", default=None)
    ap.add_argument("--tol-mm", type=float, default=2.0)
    ap.add_argument("--unsure-mm", type=float, default=2.0)
    args = ap.parse_args()
    if args.members is None:
        args.members = [n for n in ["prior_res"] + ["prior_res_s%d" % s for s in range(2, 6)]
                        if (T.HERE / "runs3d" / n / "best.pt").exists()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nets = [load_run(n, device)[0] for n in args.members]
    print("Ensemble of %d: %s | tolerance %.1f mm | unsure above %.1f mm" % (
        len(nets), ", ".join(args.members), args.tol_mm, args.unsure_mm))

    rows = []
    for split in ("val", "test"):
        for path in T.split_files(split):
            d = T.prepare(path, R)
            batch = {k: torch.from_numpy(d[k])[None, None].to(device) for k in T.INPUT_CHOICES}
            with torch.no_grad():
                preds = np.stack([net(batch)[0, 0].float().cpu().numpy() for net in nets])
            mean = preds.mean(0)                                  # the ensemble's answer: average of the members
            peaks = np.stack([peak_ijk(relative_pressure(p)) for p in preds])
            spread = float(np.sqrt(((peaks - peak_ijk(mean)) ** 2).sum(1).mean())) * VOX
            tr = (d["tr"].astype(float) + 1) / 2 * 255 * (R / 256.0)       # transducer points, in R-grid voxels
            target, _ = T.fit_sphere(tr)
            truth, true_off, _ = decide(d["p"], target, d["ct"], args.tol_mm)
            call, pred_off, in_bone = decide(mean, target, d["ct"], args.tol_mm)
            if len(nets) > 1 and spread > args.unsure_mm:
                call = "UNSURE"
            s_mean = T.score(mean, d["p"], R)
            s_members = [T.score(p, d["p"], R) for p in preds]
            rows.append(dict(split=split, sample=T.sample_id(path), truth=truth, call=call,
                             kwave_peak_to_target_mm=round(true_off, 1), pred_peak_to_target_mm=round(pred_off, 1),
                             member_spread_mm=round(spread, 2),
                             ens_rel_l2=round(s_mean["relative_l2"], 4),
                             ens_focus_err_mm=round(s_mean["focal_position_error_mm"], 2),
                             member_rel_l2=round(float(np.mean([m["relative_l2"] for m in s_members])), 4),
                             member_focus_err_mm=round(float(np.mean([m["focal_position_error_mm"] for m in s_members])), 2)))
            print("  %-5s %-18s k-Wave says %-6s box says %-6s  members disagree by %.1f mm" % (
                split, rows[-1]["sample"], truth, call, spread), flush=True)

    for split in ("val", "test"):
        r = [x for x in rows if x["split"] == split]
        sure = [x for x in r if x["call"] != "UNSURE"]
        right = sum(x["call"] == x["truth"] for x in sure)
        print("\n%s (%d heads): k-Wave GO in %d | box UNSURE %d | correct on the rest %d/%d" % (
            split.upper(), len(r), sum(x["truth"] == "GO" for x in r), len(r) - len(sure), right, len(sure)))
        print("  median rel-L2: ensemble %.3f, single member (mean) %.3f | median focus error: ensemble %.1f mm, member %.1f mm" % (
            np.median([x["ens_rel_l2"] for x in r]), np.median([x["member_rel_l2"] for x in r]),
            np.median([x["ens_focus_err_mm"] for x in r]), np.median([x["member_focus_err_mm"] for x in r])))
        if len(nets) > 1:
            print("  does disagreement track real error? rank correlation (spread vs focus error) = %.2f" %
                  spearman([x["member_spread_mm"] for x in r], [x["ens_focus_err_mm"] for x in r]))
    out = T.HERE / "runs3d" / "decisions.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("\nSaved", out)


if __name__ == "__main__":
    main()
