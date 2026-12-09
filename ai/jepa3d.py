"""JEPA pretraining for the transformer U-Net (I-JEPA idea, in 3D). No k-Wave fields are used here.

JEPA = Joint-Embedding Predictive Architecture (Assran et al., CVPR 2023). The encoder learns by
playing a fill-in-the-blank game in feature space, not in voxel space:
  1. Hide a few blocks of the input volume (CT, mask, and our linear-model fields).
  2. The "context" encoder sees what is left and produces one feature vector per 8^3-voxel cell.
  3. A small "predictor" transformer guesses the features of the hidden cells.
  4. The "target" encoder sees the WHOLE input; its features at the hidden cells are the answers.
     It is not trained by gradients: it is a slow moving average (EMA) of the context encoder.
     That, plus never back-propagating into it, is what stops both encoders from cheating by
     outputting the same constant for everything ("collapse").
To win the game the encoder must learn how skull, transducer and field fit together, which is
what the field-prediction task later needs. Then train3d.py --arch tx --init <encoder.pt> fine-tunes it.

The comparison this is for (same 255 training heads, same network, same fine-tuning):
    tx_scratch : transformer U-Net trained on k-Wave from random weights
    tx_jepa    : the same, but its encoder starts from these JEPA weights
JEPA gets extra compute (this pretraining), so the report must say so.

    python jepa3d.py                       (40 epochs on the training heads, about 1 h)
    python jepa3d.py --smoke               (code check: 2 tiny epochs on the test files; numbers mean nothing)
Writes runs3d/jepa/encoder.pt, config.json, log.csv
"""
import argparse
import copy
import csv
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import tfus3d as T
from train3d import load_all, make_batch

ENCODER_PARTS = ("down.", "proj_in.", "pos", "tx.", "norm.")    # the half of TxUNet3D that JEPA trains


def pick_blocks(grid, n_blocks, size, rng):
    """Choose n cubic blocks of size^3 cells on the grid^3 token grid. Returns a flat 0/1 array of hidden cells."""
    hide = np.zeros((grid, grid, grid), bool)
    for _ in range(n_blocks):
        i, j, k = rng.integers(0, grid - size + 1, size=3)
        hide[i:i + size, j:j + size, k:k + size] = True
    return hide


class Predictor(nn.Module):
    """Small transformer: context features + 'mask' placeholders at the hidden cells -> guesses there."""

    def __init__(self, dim, n_tokens, pdim=96, layers=3, heads=4):
        super().__init__()
        self.inp = nn.Linear(dim, pdim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pdim))       # "something is hidden here"
        self.pos = nn.Parameter(torch.randn(1, n_tokens, pdim) * 0.02)
        layer = nn.TransformerEncoderLayer(pdim, heads, 4 * pdim, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.tx = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(pdim, dim)

    def forward(self, ctx, hidden):                                   # hidden: [B, n_tokens] bool
        x = self.inp(ctx)
        x = torch.where(hidden[..., None], self.mask_token.expand_as(x), x) + self.pos
        return self.out(self.tx(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="jepa")
    ap.add_argument("--inputs", nargs="+", default=["ct", "mask", "ff", "ps"], choices=T.INPUT_CHOICES)
    ap.add_argument("--res", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--blocks", type=int, default=4, help="hidden blocks per head")
    ap.add_argument("--block-size", type=int, default=4, help="block edge in cells (1 cell = 8^3 voxels)")
    ap.add_argument("--ema", type=float, default=0.996, help="start of the target encoder's averaging rate (rises to 1)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.res, args.epochs, args.block_size = 48, 2, 2
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    files = T.split_files("test") if args.smoke else T.split_files("train")   # inputs only: no k-Wave fields used
    print("Device %s | JEPA on %d heads | %d^3 | inputs %s" % (device, len(files), args.res, args.inputs))
    data = load_all(files, args.res, device, "train")

    net = T.TxUNet3D(args.inputs, res=args.res).to(device)          # same defaults as train3d.py --arch tx
    target = copy.deepcopy(net).eval()                              # the EMA copy: never trained directly
    for p in target.parameters():
        p.requires_grad_(False)
    g = net.grid
    pred = Predictor(net.dim, g ** 3).to(device)
    enc_params = [p for n, p in net.named_parameters() if n.startswith(ENCODER_PARTS)]
    opt = torch.optim.AdamW(enc_params + list(pred.parameters()), lr=args.lr, weight_decay=0.05)
    steps = args.epochs * max(1, len(data) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    print("Encoder %d weights, predictor %d weights" % (sum(p.numel() for p in enc_params),
                                                         sum(p.numel() for p in pred.parameters())))

    out = T.HERE / "runs3d" / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**vars(args), "n_train": len(data)}, indent=1))
    log = open(out / "log.csv", "w", newline="")
    writer = csv.writer(log); writer.writerow(["epoch", "loss", "target_feature_spread", "seconds"])
    up = args.res // g                                              # voxels per cell edge (8)
    step, t0 = 0, time.time()
    for epoch in range(1, args.epochs + 1):
        net.train(); pred.train()
        order = rng.permutation(len(data)); total, spread, n = 0.0, 0.0, 0
        for i in range(0, len(order) - args.batch + 1, args.batch):
            flip = [ax for ax in (2, 3, 4) if rng.random() < 0.5]
            batch = make_batch([data[j] for j in order[i:i + args.batch]], device, flip)
            hid = np.stack([pick_blocks(g, args.blocks, args.block_size, rng) for _ in range(args.batch)])
            hid_t = torch.from_numpy(hid).to(device)                                     # [B, g, g, g]
            hide_vox = hid_t[:, None].float().repeat_interleave(up, 2).repeat_interleave(up, 3).repeat_interleave(up, 4)
            hidden = hid_t.flatten(1)                                                     # [B, g^3]
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                with torch.no_grad():
                    answer, _ = target.encode(batch)                                     # sees everything
                    answer = F.layer_norm(answer.float(), answer.shape[-1:])
                ctx, _ = net.encode(batch, hide=hide_vox)                                 # sees the rest only
                guess = pred(ctx, hidden)
            loss = F.smooth_l1_loss(guess.float()[hidden], answer[hidden])
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            # EMA: target = m * target + (1 - m) * context encoder, with m rising from args.ema to 1
            m = args.ema + (1 - args.ema) * step / max(1, steps - 1); step += 1
            with torch.no_grad():
                for pt, pc in zip(target.parameters(), net.parameters()):
                    pt.mul_(m).add_(pc.detach(), alpha=1 - m)
            total += loss.item(); n += 1
            spread += answer.std(dim=1).mean().item()    # near 0 would mean collapse (all cells alike)
        writer.writerow([epoch, round(total / n, 5), round(spread / n, 4), round(time.time() - t0)]); log.flush()
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print("epoch %3d  loss %.4f  target feature spread %.3f  (%.0f s)" % (
                epoch, total / n, spread / n, time.time() - t0), flush=True)
    log.close()
    # Save the TARGET encoder (the smoothed one), as I-JEPA does, keeping only the encoder half.
    state = {k: v for k, v in target.state_dict().items() if k.startswith(ENCODER_PARTS)}
    torch.save(state, out / "encoder.pt")
    print("Saved %s (%d tensors)" % (out / "encoder.pt", len(state)))
    if args.smoke:
        print("SMOKE RUN: the numbers mean nothing; only that the code runs.")


if __name__ == "__main__":
    main()
