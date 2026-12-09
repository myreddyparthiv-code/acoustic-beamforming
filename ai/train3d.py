"""Train a 3D pressure-field network on TFUScapes, built to be compared with DeepTFUS.

Same data, same normalisation, same loss and same metrics as the DeepTFUS reproduction,
but at a lower resolution so it fits a small GPU. The experiment this script is for:
does it help to give the network OUR linear physics model as an extra input?

    python train3d.py --name ct_mask    --inputs ct mask              # plain: CT + where the transducer is
    python train3d.py --name prior      --inputs ct mask ff ps        # + free-field and phase-screen priors
    python train3d.py --name prior_res  --inputs ct mask ff ps --residual   # learn only the correction to the prior
    python train3d.py --name prior_res_s2 --inputs ct mask ff ps --residual --seed 2      # one ensemble member
    python train3d.py --name prior_res_gan --inputs ct mask ff ps --residual --gan       # conditional GAN version
    python train3d.py --name tx_scratch --inputs ct mask ff ps --residual --arch tx      # transformer, from scratch
    python train3d.py --name tx_jepa --inputs ct mask ff ps --residual --arch tx --init runs3d/jepa/encoder.pt
    python train3d.py --help

It trains on whatever train/val simulations have been downloaded (see download_external.py --train N).
--smoke runs two tiny epochs on the TEST files just to prove the code works; never report those numbers.

Writes ai/runs3d/<name>/ : best.pt (weights), config.json, log.csv.  Then:  python eval3d.py --runs <name>
Needs:  pip install torch numpy scipy
"""
import argparse
import csv
import json
import time

import numpy as np
import torch

import tfus3d as T


def load_all(files, R, device, label):
    """Prepare (or read from cache) every file and keep the arrays in memory."""
    data = []
    for n, f in enumerate(files, 1):
        data.append(T.prepare(f, R, device=device))
        if n % 10 == 0 or n == len(files):
            print("  %s: %d/%d prepared" % (label, n, len(files)), flush=True)
    return data


def make_batch(items, device, flip=None):
    """Stack samples into tensors of shape [batch, 1, R, R, R]. flip = axes to mirror (augmentation)."""
    batch = {}
    for k in T.INPUT_CHOICES + ("p",):
        x = torch.from_numpy(np.stack([d[k] for d in items]))[:, None]
        if flip:
            x = torch.flip(x, dims=flip)        # mirror image: a new, equally valid head + transducer + field
        batch[k] = x.to(device)
    return batch


def main():
    ap = argparse.ArgumentParser(description="Train a 3D field network comparable with DeepTFUS.")
    ap.add_argument("--name", required=True)
    ap.add_argument("--inputs", nargs="+", default=["ct", "mask"], choices=T.INPUT_CHOICES)
    ap.add_argument("--residual", action="store_true", help="predict a correction to the phase-screen prior")
    ap.add_argument("--res", type=int, default=96, help="grid size; 96 = 1.33 mm voxels. Must be divisible by 8")
    ap.add_argument("--width", type=int, default=16, help="channels in the first level (doubles each level)")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--smoke", action="store_true", help="code check only: 2 epochs at 48^3 on the test files")
    ap.add_argument("--arch", default="unet", choices=["unet", "tx", "longconv", "ebt"],
                    help="unet = convolutions only; tx = convolutional embedding + transformer at the 12^3 level; longconv = same, with FFT long convolutions instead of attention; ebt = energy-based transformer")
    ap.add_argument("--ebt-steps", type=int, default=2, help="gradient steps on the energy (EBT only)")
    ap.add_argument("--tx-dim", type=int, default=192)
    ap.add_argument("--tx-layers", type=int, default=6)
    ap.add_argument("--tx-heads", type=int, default=6)
    ap.add_argument("--init", default=None,
                    help="start the encoder from JEPA-pretrained weights (path to jepa3d.py's encoder.pt)")
    ap.add_argument("--gan", action="store_true", help="conditional GAN: also train a patch critic and fool it")
    ap.add_argument("--adv-weight", type=float, default=0.01,
                    help="how much fooling the critic counts against the field loss (GAN only)")
    args = ap.parse_args()
    if args.smoke:
        args.res, args.epochs = 48, 2
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.smoke:
        files = T.split_files("test")
        train_files, val_files = files[:-2], files[-2:]
    else:
        train_files, val_files = T.split_files("train"), T.split_files("val")
        if not train_files or not val_files:
            raise SystemExit("No training data downloaded yet. Run:  python download_external.py --train 200 --val 20")
    print("Device %s | %d train, %d val simulations | %d^3 | inputs %s%s" % (
        device, len(train_files), len(val_files), args.res, args.inputs, " (residual)" if args.residual else ""))
    train = load_all(train_files, args.res, device, "train")
    val = load_all(val_files, args.res, device, "val")

    model = T.build_net(dict(arch=args.arch, inputs=args.inputs, width=args.width, depth=args.depth,
                             residual=args.residual, tx_dim=args.tx_dim, tx_layers=args.tx_layers,
                             tx_heads=args.tx_heads, res=args.res, ebt_steps=args.ebt_steps)).to(device)
    if args.init:
        # load only the encoder half (convolutions + transformer); the decoder starts fresh.
        # strict=False: names that are not in the file (the decoder) are simply left as they are.
        state = torch.load(args.init, map_location="cpu")    # cpu first; load_state_dict copies to the GPU
        missing, unexpected = model.load_state_dict(state, strict=False)
        print("Encoder loaded from %s: %d tensors loaded, %d left fresh" % (args.init, len(state) - len(unexpected), len(missing)))
    print("Network: %d weights" % sum(p.numel() for p in model.parameters()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.epochs * max(1, len(train) // args.batch))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")     # mixed precision: 16-bit maths where safe, halves GPU memory
    critic = None
    if args.gan:
        critic = T.PatchCritic3D(args.inputs).to(device)
        opt_c = torch.optim.AdamW(critic.parameters(), lr=args.lr, betas=(0.5, 0.999))   # beta1 0.5: the usual GAN setting
        scaler_c = torch.amp.GradScaler(enabled=device == "cuda")
        bce = torch.nn.BCEWithLogitsLoss()                      # "real or fake?" as a yes/no score
        print("Critic: %d weights, adversarial weight %g" % (sum(p.numel() for p in critic.parameters()), args.adv_weight))

    out = T.HERE / "runs3d" / args.name
    out.mkdir(parents=True, exist_ok=True)
    config = {k: getattr(args, k) for k in ("inputs", "residual", "res", "width", "depth", "epochs", "batch", "lr",
                                            "smoke", "seed", "gan", "adv_weight", "arch", "tx_dim",
                                            "tx_layers", "tx_heads", "init", "ebt_steps")}
    config.update(n_train=len(train), n_val=len(val))
    (out / "config.json").write_text(json.dumps(config, indent=1))
    log = open(out / "log.csv", "w", newline="")
    writer = csv.writer(log); writer.writerow(["epoch", "train_loss", "val_rel_l2", "val_focus_mm", "seconds"])

    best, t0 = float("inf"), time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.random.permutation(len(train))
        total = 0.0
        for i in range(0, len(order) - args.batch + 1, args.batch):
            flip = [ax for ax in (2, 3, 4) if np.random.rand() < 0.5]
            batch = make_batch([train[j] for j in order[i:i + args.batch]], device, flip)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                pred = model(batch)
                loss = T.field_loss(pred.float(), batch["p"])
            if critic is not None:
                # 1) teach the critic: k-Wave fields are "real" (1), the network's are "fake" (0).
                #    detach() so this step does not change the U-Net.
                with torch.autocast(device_type=device, enabled=device == "cuda"):
                    real = critic(batch, batch["p"])
                    fake = critic(batch, pred.detach())
                    loss_c = bce(real.float(), torch.ones_like(real.float())) + bce(fake.float(), torch.zeros_like(fake.float()))
                opt_c.zero_grad()
                scaler_c.scale(loss_c).backward()
                scaler_c.step(opt_c); scaler_c.update()
                # 2) the U-Net also gets points for making the critic say "real".
                with torch.autocast(device_type=device, enabled=device == "cuda"):
                    judged = critic(batch, pred)
                    loss = loss + args.adv_weight * bce(judged.float(), torch.ones_like(judged.float()))
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update(); schedule.step()
            total += loss.item()
        model.eval()
        rows = []
        with torch.no_grad():
            for d in val:
                batch = make_batch([d], device)
                with torch.autocast(device_type=device, enabled=device == "cuda"):
                    pred = model(batch)[0, 0].float().cpu().numpy()
                rows.append(T.score(pred, d["p"], args.res))
        s = T.summarise(rows)
        n_steps = max(1, len(order) // args.batch)
        writer.writerow([epoch, round(total / n_steps, 5), round(s["relative_l2"], 4), round(s["focal_position_error_mm"], 2), round(time.time() - t0)])
        log.flush()
        if s["relative_l2"] < best:                                  # keep the weights that did best on validation
            best = s["relative_l2"]
            torch.save(model.state_dict(), out / "best.pt")
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print("epoch %3d  loss %.4f  val rel-L2 %.3f  focus error %.1f mm  (%.0f s)" % (
                epoch, total / n_steps, s["relative_l2"], s["focal_position_error_mm"], time.time() - t0), flush=True)
    log.close()
    print("Best validation rel-L2 %.3f. Saved %s" % (best, out))
    if args.smoke:
        print("SMOKE RUN: trained on test files for 2 epochs. The numbers mean nothing; only that the code runs.")


if __name__ == "__main__":
    main()
