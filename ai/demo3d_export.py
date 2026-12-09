"""Write one TFUScapes test head as 3D Slicer volumes, so the trained networks can be looked at.

No training here: it only runs the networks saved by train3d.py on one test simulation.

    python demo3d_export.py                 (picks the test head where prior_res scored closest to its median)
    python demo3d_export.py --sample A00033747_exp_1
    python demo3d_export.py --list          (shows the 10 test heads and the scores of each model)

Writes  slicer/data/nn3d/  (not in git: made from non-commercial data):
    ct.nrrd           the head CT (Hounsfield units)
    kwave.nrrd        k-Wave simulation: the "true" field the networks try to predict
    nn_physics.nrrd   prior_res: network given CT + our linear model, learns only the correction
    nn_ct_only.nrrd   ct_mask: the same network given only the CT
    linear.nrrd       our linear model alone (phase screen)
    info.json         names, scores and the focus position, read by slicer/nn3d_demo.py
Pressures are scaled so each field's own peak is 1.0. Then run slicer/open_nn3d.cmd.
"""
import argparse
import json

import numpy as np
import torch

import tfus3d as T
from eval3d import load_run

R = 96
OUT = T.HERE.parent / "slicer" / "data" / "nn3d"
MODELS = {"nn_physics": "prior_res", "nn_ct_only": "ct_mask"}       # file name -> train3d.py run name


def write_nrrd(path, vol, spacing_mm):
    """Minimal NRRD writer (the file format 3D Slicer opens directly): a text header, then raw numbers.
    NRRD lists the FASTEST-changing axis first, so the array is written in Fortran order
    (first index fastest). That keeps array axis 0 as Slicer's first axis."""
    vol = np.asarray(vol, np.float32)
    header = ("NRRD0004\ntype: float\ndimension: 3\nspace: left-posterior-superior\n"
              "sizes: %d %d %d\nspace directions: (%g,0,0) (0,%g,0) (0,0,%g)\n"
              "kinds: domain domain domain\nendian: little\nencoding: raw\nspace origin: (0,0,0)\n\n"
              % (vol.shape + (spacing_mm,) * 3))
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(vol.ravel(order="F").tobytes())


def relative_pressure(log_normed):
    """Undo log(1 + p/pmax): back to p/pmax, then rescale so this field's own peak is exactly 1."""
    p = np.expm1(np.clip(log_normed, 0, None))
    return p / max(float(p.max()), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", help="test head id, e.g. A00033747_exp_1 (see --list)")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nets = {f: load_run(run, device)[0] for f, run in MODELS.items()}

    def predict(d):
        batch = {k: torch.from_numpy(d[k])[None, None].to(device) for k in T.INPUT_CHOICES}
        with torch.no_grad():
            return {f: net(batch)[0, 0].float().cpu().numpy() for f, net in nets.items()}

    # Score every test head, so the demo can pick a typical one rather than the best-looking one.
    files = T.split_files("test")
    rows = []
    for path in files:
        d = T.prepare(path, R)
        pred = predict(d)
        s = {f: T.score(pred[f], d["p"], R) for f in pred}
        s["linear"] = T.score(d["ps"], d["p"], R)
        rows.append((T.sample_id(path), path, s))
    if args.list:
        print("%-20s %s" % ("test head", "   ".join("%-12s" % k for k in ("nn_physics", "nn_ct_only", "linear"))))
        for sid, _, s in rows:
            print("%-20s %s" % (sid, "   ".join("%5.3f %4.1fmm" % (s[k]["relative_l2"], s[k]["focal_position_error_mm"])
                                                 for k in ("nn_physics", "nn_ct_only", "linear"))))
        return
    if args.sample:
        chosen = [r for r in rows if r[0] == args.sample]
        if not chosen:
            raise SystemExit("No test head called %s. Use --list." % args.sample)
        sid, path, s = chosen[0]
    else:
        med = np.median([r[2]["nn_physics"]["relative_l2"] for r in rows])
        sid, path, s = min(rows, key=lambda r: abs(r[2]["nn_physics"]["relative_l2"] - med))

    d = T.prepare(path, R)
    pred = predict(d)
    vox = 0.5 * 256 / R                                                          # mm per voxel
    OUT.mkdir(parents=True, exist_ok=True)
    write_nrrd(OUT / "ct.nrrd", d["ct"] * 2000.0, vox)                           # back to Hounsfield units
    fields = {"kwave": d["p"], "linear": d["ps"], **pred}
    for name, vol in fields.items():
        write_nrrd(OUT / (name + ".nrrd"), relative_pressure(vol), vox)
    focus = np.unravel_index(int(np.argmax(d["p"])), d["p"].shape)              # k-Wave's hottest voxel
    info = {"sample": sid, "voxel_mm": vox, "size": R,
            "focus_ijk": [int(v) for v in focus],
            "scores": {k: {m: round(float(v[m]), 3) for m in T.KEYS} for k, v in s.items()}}
    (OUT / "info.json").write_text(json.dumps(info, indent=1))
    print("Test head %s  (relative L2: with physics %.3f, CT only %.3f, linear %.3f)" % (
        sid, s["nn_physics"]["relative_l2"], s["nn_ct_only"]["relative_l2"], s["linear"]["relative_l2"]))
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
