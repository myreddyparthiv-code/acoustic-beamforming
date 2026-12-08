"""Download other groups' pretrained models and a few test samples, for comparison only.

Run:   python download_external.py            (about 2.3 GB; safe to re-run, finished files are skipped)
       python download_external.py --train 200 --val 20     (adds training simulations: about 90 MB EACH,
                                                             so 220 of them is about 20 GB)

Everything lands in  ai/external/ , which is NOT pushed to GitHub: the weights and
data carry non-commercial licences (CC BY-NC-ND / CC BY-NC-SA) that forbid re-sharing.
Cite the sources if results are used in a report:
  DeepTFUS / TFUScapes : Srivastav et al., arXiv:2505.12998  (weights: masonwang025's reproduction)
  TUSNet               : Naftchi-Ardebili et al., Med. Phys. 53(1), 2025

Needs only Python's standard library (urllib downloads a URL, json reads the file lists).
"""
import argparse
import json
import urllib.request
from pathlib import Path

EXT = Path(__file__).resolve().parent / "external"
HF = "https://huggingface.co"
N_TEST, PER_SUBJECT = 10, 2                     # 10 test simulations, at most 2 from one person's skull


def fetch(url, dest, expect=None):
    """Download url to dest unless it is already there (with the expected size, when known)."""
    dest = Path(dest)
    if dest.exists() and (expect is None or dest.stat().st_size == expect):
        print("  have   ", dest.name)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")   # write under another name first, so a broken download is never mistaken for a finished one
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
        done = 0
        while True:
            block = r.read(1 << 20)              # 1 MB at a time
            if not block:
                break
            f.write(block)
            done += len(block)
    part.replace(dest)
    print("  fetched %s (%.1f MB)" % (dest.name, done / 1e6), flush=True)


def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def pick(lines, n, per_subject):
    """The first n simulations, taking at most per_subject from each person's skull (more skulls = more variety)."""
    picked, per = [], {}
    for line in sorted(lines):
        subject = line.split("/")[0]
        if per.get(subject, 0) < per_subject and len(picked) < n:
            picked.append(line)
            per[subject] = per.get(subject, 0) + 1
    return picked


def deeptfus(n_train=0, n_val=0):
    print("DeepTFUS reproduction: base checkpoint")
    for f in get_json(HF + "/api/models/masonwang025/deeptfus-base/tree/main"):
        if f["type"] == "file":
            fetch("%s/masonwang025/deeptfus-base/resolve/main/%s" % (HF, f["path"]),
                  EXT / "weights" / "deeptfus-base" / f["path"], f["size"])

    print("TFUScapes: split lists and %d test simulations" % N_TEST)
    # Same folder layout the reproduction's own code expects (deeptfus/data/splits.py).
    snap = (EXT / "deeptfus" / "external" / "hf_cache" / "datasets--vinkle-srivastav--TFUScapes"
            / "snapshots" / "1c410548e40c491cedd779648257a1c9eaee3587")
    base = HF + "/datasets/vinkle-srivastav/TFUScapes/resolve/main/"
    for name in ("train", "val", "test"):
        fetch(base + "splits/%s.txt" % name, snap / "splits" / (name + ".txt"))
    fetch(base + "License.txt", snap / "License.txt")
    for split, n, per_subject in (("test", N_TEST, PER_SUBJECT), ("val", n_val, 2), ("train", n_train, 3)):
        lines = (snap / "splits" / (split + ".txt")).read_text().split()
        for rel in pick(lines, n, per_subject):
            fetch(base + "data/" + rel, snap / "data" / rel)


def tusnet():
    print("TUSNet: weights and sample simulations (figshare)")
    for article in (28373912, 28102640):         # the model, then the sample data
        for f in get_json("https://api.figshare.com/v2/articles/%d" % article)["files"]:
            fetch(f["download_url"], EXT / "tusnet_data" / f["name"], f["size"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=0, help="number of TRAINING simulations to add (about 90 MB each)")
    ap.add_argument("--val", type=int, default=0, help="number of VALIDATION simulations to add")
    args = ap.parse_args()
    deeptfus(args.train, args.val)
    tusnet()
    total = sum(p.stat().st_size for p in EXT.rglob("*") if p.is_file())
    print("Done. ai/external now holds %.2f GB" % (total / 1e9))
