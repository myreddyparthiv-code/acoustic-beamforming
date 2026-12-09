"""Shared pieces for 3D pressure-field models on the public TFUScapes data.

TFUScapes (Srivastav et al., arXiv:2505.12998): k-Wave simulations of a single bowl
transducer (500 kHz) focused through 125 different skulls. Each file holds a 256^3
pseudo-CT, the 256^3 pressure amplitude and the transducer's surface points; voxels are 0.5 mm.

What is in this file
  linear_model()   OUR physics model moved onto their geometry: every surface point is a
                   point source (superposition, as in matlab/functions/fus3d_field.m), and
                   the skull only shifts each source's timing and lowers its strength
                   (straight ray to the focus, as in fus3d_simulate.m with skull_model="straight").
  prepare()        turns one TFUScapes file into small arrays at a chosen resolution and
                   caches them, including the two linear-model fields as "physics priors".
  UNet3D           a compact 3D U-Net that maps (CT, transducer, priors) -> pressure field.
  field_loss()     the DeepTFUS paper's loss, so trained models are comparable.
  score()          the metric suite of the DeepTFUS reproduction (external/deeptfus/eval.py).

Needs:  pip install torch numpy scipy
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
EXT = HERE / "external"
SNAP = (EXT / "deeptfus" / "external" / "hf_cache" / "datasets--vinkle-srivastav--TFUScapes"
        / "snapshots" / "1c410548e40c491cedd779648257a1c9eaee3587")

F0 = 500e3            # Hz, TFUScapes driving frequency (the same as our project)
C0 = 1500.0           # m/s, water / soft tissue in their simulations
VOXEL = 0.5e-3        # m, edge of one voxel of the original 256^3 grid
INPUT_CHOICES = ("ct", "mask", "ff", "ps")   # CT, transducer mask, free-field prior, phase-screen prior


# ---------------------------------------------------------------- files
def split_files(name):
    """Paths of the downloaded simulations that belong to split 'train', 'val' or 'test'."""
    wanted = set((SNAP / "splits" / (name + ".txt")).read_text().split())
    return [p for p in sorted((SNAP / "data").glob("*/*.npz")) if p.parent.name + "/" + p.name in wanted]


def sample_id(path):
    return Path(path).parent.name + "_" + Path(path).stem


# ---------------------------------------------------------------- our linear model on their geometry
def fit_sphere(points):
    """Centre and radius of the sphere through a set of points (least squares).
    The transducer is a spherical bowl, so the centre is its geometric focus."""
    A = np.c_[2 * points, np.ones(len(points))]
    sol, *_ = np.linalg.lstsq(A, (points ** 2).sum(1), rcond=None)
    centre = sol[:3]
    return centre, math.sqrt(sol[3] + (centre ** 2).sum())


def skull_per_source(ct, src, focus, n_steps=384):
    """Skull time shift (s) and amplitude factor for every source point: straight ray to the focus.

    Bone is faster than water, so a ray through bone arrives early (negative shift), and bone
    absorbs. Speed and absorption come from the CT with the mapping the TFUScapes paper used.
    ct: 256^3 torch tensor (HU); src: N x 3 voxel indices; focus: 3 voxel indices.
    """
    dev = ct.device
    t = torch.linspace(0, 1, n_steps, device=dev)[None, :, None]             # position along the ray, 0..1
    pts = src[:, None, :] * (1 - t) + focus[None, None, :] * t               # N x steps x 3 voxel positions
    # grid_sample reads a volume at arbitrary positions (trilinear). It wants positions as
    # (x, y, z) in -1..1 where x is the LAST array axis, hence the flip and the rescaling.
    grid = (pts.flip(-1) / 255.0 * 2 - 1)[None, :, :, None, :]
    hu = F.grid_sample(ct[None, None], grid, mode="bilinear", align_corners=True)[0, 0, :, :, 0]
    bone = hu > 300                                                            # below 300 HU the paper treats tissue as water
    c = torch.where(bone, 1500 + 1600 * hu.clamp(max=2000) / 2000, torch.full_like(hu, C0))
    alpha = 4 + 4.7 * (1 - torch.sqrt(((hu - 300) / 1700).clamp(0, 1)))        # dB/(MHz cm) in bone
    ds = (focus[None] - src).norm(dim=1, keepdim=True) * VOXEL / (n_steps - 1)  # metres per step
    dt = ((1 / c - 1 / C0) * ds).sum(1)                                         # seconds; negative through bone
    loss_db = (torch.where(bone, alpha, torch.zeros_like(alpha)) * (F0 / 1e6) * ds * 100).sum(1)
    return dt, 10 ** (-loss_db / 20)


def linear_model(ct, tr, R, n_src=2000, device="cpu", seed=0):
    """Pressure amplitude on an R^3 grid from our superposition model. Returns (free_field, with_skull).

    p(x) = | sum_n a_n * exp(-j (k r_n + w dt_n)) / r_n |     with r_n = distance source n -> x
    free_field uses a_n = 1, dt_n = 0. with_skull uses the per-source skull values from
    skull_per_source(): the "phase screen" idea of our MATLAB model. The transducer is one
    element, so all sources fire together; there are no steering delays here.
    """
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(tr), size=min(n_src, len(tr)), replace=False)
    src = torch.as_tensor(tr[pick], dtype=torch.float32, device=device)
    focus_np, _ = fit_sphere(tr.astype(np.float64))
    focus = torch.as_tensor(focus_np, dtype=torch.float32, device=device)
    dt, amp = skull_per_source(torch.as_tensor(ct, dtype=torch.float32, device=device), src, focus)

    centres = (torch.arange(R, device=device, dtype=torch.float32) + 0.5) * (256.0 / R) - 0.5   # voxel centres, in 256-grid units
    X = torch.stack(torch.meshgrid(centres, centres, centres, indexing="ij"), -1).reshape(-1, 3)
    k = 2 * math.pi * F0 / C0
    ff = torch.zeros(len(X), dtype=torch.complex64, device=device)
    ps = torch.zeros_like(ff)
    chunk = max(1, int(3e7 // len(X)))                                          # sources per step: keeps memory near 0.5 GB
    for i in range(0, len(src), chunk):
        r = torch.cdist(X, src[i:i + chunk]) * VOXEL                           # voxels x sources, metres
        r = r.clamp(min=VOXEL)                                                  # a voxel on the transducer itself: avoid 1/0
        wave = torch.exp(-1j * k * r) / r
        ff += wave.sum(1)
        ps += (wave * (amp[i:i + chunk] * torch.exp(-1j * 2 * math.pi * F0 * dt[i:i + chunk]))[None]).sum(1)
    return ff.abs().reshape(R, R, R).cpu().numpy(), ps.abs().reshape(R, R, R).cpu().numpy()


# ---------------------------------------------------------------- data preparation
def log_norm(p):
    """The DeepTFUS normalisation: log(1 + p / max p). The peak becomes log(2) = 0.693."""
    return np.log1p(np.clip(p, 0, None) / max(float(p.max()), 1e-12)).astype(np.float32)


def resize(vol, R):
    t = torch.from_numpy(np.asarray(vol, dtype=np.float32))[None, None]
    return F.interpolate(t, size=(R, R, R), mode="trilinear", align_corners=False)[0, 0].numpy()


def prepare(path, R, device="cpu"):
    """One TFUScapes file -> dict of R^3 arrays, cached on disk so the slow part runs once.
    Same normalisations as the DeepTFUS reproduction's loader (external/deeptfus/data/loader.py)."""
    cache = EXT / "cache" / ("R%d" % R) / (sample_id(path) + ".npz")
    if cache.exists():
        with np.load(cache) as d:
            return {k: d[k].astype(np.float32) for k in d.files}
    with np.load(path) as d:
        ct, pmap, tr = d["ct"].astype(np.float32), d["pmap"].astype(np.float32), d["tr_coords"]
    ff, ps = linear_model(ct, tr, R, device=device)
    mask = np.zeros((R, R, R), np.float32)                                      # where the transducer surface is
    idx = np.clip((tr * (R / 256.0)).astype(int), 0, R - 1)
    mask[idx[:, 0], idx[:, 1], idx[:, 2]] = 1
    stride = max(1, len(tr) // 512)                                             # 512 surface points, as the DeepTFUS loader picks them
    out = {
        "ct": np.clip(resize(ct, R) / 2000.0, 0, 1.5),
        "p": log_norm(resize(pmap, R)),
        "mask": mask, "ff": log_norm(ff), "ps": log_norm(ps),
        "tr": (tr[::stride][:512].astype(np.float32) / 255.0) * 2 - 1,
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **{k: v.astype(np.float16) for k, v in out.items()})   # float16 halves the cache size
    return out


# ---------------------------------------------------------------- network
class Block(nn.Module):
    """Two 3x3x3 convolutions, each followed by normalisation and a bend."""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(c_in, c_out, 3, padding=1), nn.GroupNorm(min(8, c_out), c_out), nn.SiLU(),
            nn.Conv3d(c_out, c_out, 3, padding=1), nn.GroupNorm(min(8, c_out), c_out), nn.SiLU())

    def forward(self, x):
        return self.net(x)


class UNet3D(nn.Module):
    """A U-Net looks at the volume at several scales: it halves the grid on the way down
    (coarse view, wide context), doubles it on the way up, and passes the fine detail
    across with "skip" connections.

    inputs  : which channels it is given, e.g. ("ct", "mask") or ("ct", "mask", "ps")
    residual: if True and the phase-screen prior "ps" is an input, the network only learns
              the CORRECTION to that prior (output = ps + network), not the whole field.
    """

    def __init__(self, inputs=("ct", "mask"), width=16, depth=4, residual=False):
        super().__init__()
        self.inputs, self.residual = tuple(inputs), bool(residual and "ps" in inputs)
        widths = [width * 2 ** i for i in range(depth)]
        self.down = nn.ModuleList(Block(a, b) for a, b in zip([len(inputs)] + widths[:-1], widths))
        self.up = nn.ModuleList(nn.ConvTranspose3d(b, a, 2, stride=2) for a, b in zip(widths[:-1], widths[1:]))
        self.merge = nn.ModuleList(Block(2 * a, a) for a in widths[:-1])
        self.out = nn.Conv3d(width, 1, 1)
        if self.residual:                       # start from "correction = 0", i.e. exactly the physics prior
            nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, batch):
        x = torch.cat([batch[k] for k in self.inputs], dim=1)                   # stack the chosen channels
        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else F.max_pool3d(x, 2))
            skips.append(x)
        for i in reversed(range(len(self.up))):
            x = self.merge[i](torch.cat([self.up[i](x), skips[i]], dim=1))
        y = self.out(x)
        return batch["ps"] + y if self.residual else y


class TxUNet3D(nn.Module):
    """U-Net with a transformer at its coarsest level (the TransUNet idea, in 3D).

    The convolution levels shrink 96^3 to 12^3. Each of those 12^3 = 1728 cells becomes a "token",
    and transformer layers let every token look at every other one (self-attention), so a skull
    patch on one side can affect the field on the other side in a single step. Convolutions only
    see neighbours. The decoder is the U-Net's, with the same skip connections.
    A pure transformer on 96^3 voxels would need far more than 6 GB, which is why the convolutions
    shrink the volume first.

    encode() is split out so JEPA pretraining (jepa3d.py) can train just this part.
    """

    def __init__(self, inputs=("ct", "mask"), width=16, depth=4, residual=False,
                 dim=192, layers=6, heads=6, res=96):
        super().__init__()
        self.inputs, self.residual = tuple(inputs), bool(residual and "ps" in inputs)
        widths = [width * 2 ** i for i in range(depth)]
        self.grid = res // 2 ** (depth - 1)                                     # 12 at 96^3
        self.dim = dim
        self.down = nn.ModuleList(Block(a, b) for a, b in zip([len(inputs)] + widths[:-1], widths))
        self.proj_in = nn.Conv3d(widths[-1], dim, 1)                            # features -> token vectors
        self.pos = nn.Parameter(torch.randn(1, self.grid ** 3, dim) * 0.02)     # learned "where am I" for each token
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.tx = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.proj_out = nn.Conv3d(dim, widths[-1], 1)
        self.up = nn.ModuleList(nn.ConvTranspose3d(b, a, 2, stride=2) for a, b in zip(widths[:-1], widths[1:]))
        self.merge = nn.ModuleList(Block(2 * a, a) for a in widths[:-1])
        self.out = nn.Conv3d(width, 1, 1)
        if self.residual:
            nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def encode(self, batch, hide=None):
        """Returns (tokens [B, 1728, dim], skip features). hide: [B,1,R,R,R] of 0/1, voxels to blank out."""
        x = torch.cat([batch[k] for k in self.inputs], dim=1)
        if hide is not None:
            x = x * (1 - hide)
        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else F.max_pool3d(x, 2))
            skips.append(x)
        t = self.proj_in(x).flatten(2).transpose(1, 2) + self.pos              # [B, C, g, g, g] -> [B, g^3, C]
        return self.norm(self.tx(t)), skips

    def forward(self, batch):
        t, skips = self.encode(batch)
        b, g = t.shape[0], self.grid
        x = self.proj_out(t.transpose(1, 2).reshape(b, self.dim, g, g, g)) + skips[-1]
        for i in reversed(range(len(self.up))):
            x = self.merge[i](torch.cat([self.up[i](x), skips[i]], dim=1))
        y = self.out(x)
        return batch["ps"] + y if self.residual else y


class LongConv3D(nn.Module):
    """One long-convolution block (Hyena idea, Poli et al. 2023, in 3D) on the 12^3 token grid.

    Instead of attention, every channel is convolved with a kernel as big as the whole grid, so
    each cell still "sees" every other cell, like a transformer, but the cost grows like N log N
    (done with the FFT) instead of N^2. The kernel is not stored voxel by voxel: a tiny network
    makes it from the offset (dx, dy, dz), times a learned decay with distance. That keeps the
    weight count small and makes nearby cells matter more unless training says otherwise.
    A gate (multiply by a second learned signal) lets the block switch paths on and off per cell.
    For a signals-and-systems reader: this is a learned linear shift-invariant filter, applied by
    multiplying spectra, with a nonlinear gate after it.
    """

    def __init__(self, dim, grid, hidden=32, freqs=4):
        super().__init__()
        self.grid, self.dim = grid, dim
        n = 2 * grid                                                     # zero-pad to 2g: linear, not circular, convolution
        o = torch.arange(n); o = torch.where(o < grid, o, o - n).float() / grid      # signed offsets, -1..1
        off = torch.stack(torch.meshgrid(o, o, o, indexing="ij"), -1).reshape(-1, 3)  # [(2g)^3, 3]
        f = 2.0 ** torch.arange(freqs) * math.pi
        feat = torch.cat([off] + [fn(off[..., None] * f).flatten(1) for fn in (torch.sin, torch.cos)], 1)
        self.register_buffer("feat", feat)                               # fixed position features of each offset
        self.register_buffer("dist", off.norm(dim=1))                    # distance of each offset
        self.kernel_net = nn.Sequential(nn.Linear(feat.shape[1], hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.decay = nn.Parameter(torch.linspace(0.5, 4.0, dim))         # each channel its own reach
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.inp = nn.Linear(dim, 2 * dim)                               # value and gate
        self.outp = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def kernel(self):
        k = self.kernel_net(self.feat) * torch.exp(-self.decay.abs()[None] * self.dist[:, None])
        n = 2 * self.grid
        return k.t().reshape(self.dim, n, n, n)

    def forward(self, t):                                                # t: [B, g^3, dim]
        b, g = t.shape[0], self.grid
        v, gate = self.inp(self.norm1(t)).chunk(2, dim=-1)
        v = v.float().transpose(1, 2).reshape(b, self.dim, g, g, g)      # FFT in 32-bit: 24 is not a power of 2
        n = 2 * g
        V = torch.fft.rfftn(v, s=(n, n, n), dim=(2, 3, 4))
        K = torch.fft.rfftn(self.kernel().float(), dim=(1, 2, 3))
        y = torch.fft.irfftn(V * K[None], s=(n, n, n), dim=(2, 3, 4))[..., :g, :g, :g]
        y = y.reshape(b, self.dim, -1).transpose(1, 2).to(t.dtype)
        t = t + self.outp(y * F.gelu(gate))
        return t + self.mlp(self.norm2(t))


class LongConvUNet3D(TxUNet3D):
    """TxUNet3D with its transformer layers swapped for long-convolution blocks. Same everything else."""

    def __init__(self, inputs=("ct", "mask"), width=16, depth=4, residual=False, dim=192, layers=6, res=96):
        super().__init__(inputs, width, depth, residual, dim, layers, 6, res)
        self.tx = nn.Sequential(*[LongConv3D(dim, self.grid) for _ in range(layers)])


class EnergyTx3D(nn.Module):
    """Energy-based transformer (EBT idea, Gladstone et al. 2025), for 3D fields.

    The other networks map inputs -> field in one pass. This one learns a SCORE instead:
    E(inputs, y) is low when the candidate field y fits the head and transducer. To predict, it
    starts from our linear phase-screen field and walks downhill on E for a few steps:
        y <- y - step * dE/dy
    Training unrolls those steps and compares the final y with k-Wave, so the network learns an
    energy whose downhill direction points toward k-Wave ("learning to optimise").
    The energy is a conv-embedding transformer (same encoder as TxUNet3D, smaller) that sees the
    inputs plus y, gives one number per 8^3 cell, and sums them. The gradient dE/dy comes back to
    every voxel through the convolutions, so the update is full resolution.
    The output head starts at zero, so before training dE/dy = 0 and the prediction IS the
    linear model, as with the residual U-Net.
    Cost: every step needs a forward and a backward pass, and training back-propagates through
    those gradients (second derivatives), so it is slower and needs more memory than the others.
    """

    def __init__(self, inputs=("ct", "mask", "ff", "ps"), width=16, depth=4, dim=128, layers=4, heads=4,
                 res=96, steps=2):
        super().__init__()
        self.inputs, self.steps = tuple(inputs), steps
        self.enc = TxUNet3D(list(inputs) + ["y"], width, depth, False, dim, layers, heads, res)
        self.enc.up, self.enc.merge, self.enc.proj_out, self.enc.out = None, None, None, None   # decoder unused
        self.head = nn.Linear(dim, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        self.log_step = nn.Parameter(torch.tensor(0.0))                  # learned step size, kept positive via exp

    def energy(self, batch, y):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel(SDPBackend.MATH):                               # the fast attention kernels cannot do 2nd derivatives
            t, _ = self.enc.encode({**batch, "y": y})
        return self.head(t.float()).sum()                                # samples are independent, so one sum is fine

    def forward(self, batch):
        y = (batch["ps"] if "ps" in self.inputs else torch.zeros_like(batch["ct"])).detach().float()
        with torch.enable_grad():                                        # needed even when evaluating under no_grad
            for _ in range(self.steps):
                if not y.requires_grad:
                    y = y.requires_grad_(True)
                g, = torch.autograd.grad(self.energy(batch, y), y, create_graph=self.training)
                y = y - self.log_step.exp() * g
                if not self.training:
                    y = y.detach()
        return y


def build_net(cfg):
    """The right network for a saved config: 'unet' (default), 'tx', 'longconv' or 'ebt'."""
    arch = cfg.get("arch", "unet")
    if arch == "ebt":
        return EnergyTx3D(cfg["inputs"], cfg["width"], cfg["depth"], cfg["tx_dim"], cfg["tx_layers"],
                          cfg["tx_heads"], cfg["res"], cfg.get("ebt_steps", 2))
    if arch == "longconv":
        return LongConvUNet3D(cfg["inputs"], cfg["width"], cfg["depth"], cfg["residual"],
                              cfg["tx_dim"], cfg["tx_layers"], cfg["res"])
    if arch == "tx":
        return TxUNet3D(cfg["inputs"], cfg["width"], cfg["depth"], cfg["residual"],
                        cfg["tx_dim"], cfg["tx_layers"], cfg["tx_heads"], cfg["res"])
    return UNet3D(cfg["inputs"], cfg["width"], cfg["depth"], cfg["residual"])


class PatchCritic3D(nn.Module):
    """The "discriminator" of a conditional GAN (pix2pix style, in 3D).

    It sees the network's inputs together with a pressure field and scores each small patch:
    high = "looks like k-Wave", low = "looks made up". The U-Net is then also trained to fool it,
    which pushes it toward sharp, realistic focal spots instead of blurry averages.
    Three stride-2 convolutions: each output value judges a patch about 1/8 of the grid wide.
    """

    def __init__(self, inputs, width=16):
        super().__init__()
        self.inputs = tuple(inputs)
        c = len(inputs) + 1                                                      # the inputs plus the field being judged
        layers = []
        for w in (width, 2 * width, 4 * width):
            layers += [nn.Conv3d(c, w, 4, stride=2, padding=1), nn.GroupNorm(min(8, w), w), nn.LeakyReLU(0.2)]
            c = w
        layers.append(nn.Conv3d(c, 1, 3, padding=1))                             # one realism score per patch
        self.net = nn.Sequential(*layers)

    def forward(self, batch, field):
        return self.net(torch.cat([batch[k] for k in self.inputs] + [field], dim=1))


# ---------------------------------------------------------------- loss and metrics
def field_loss(pred, target, alpha=5.0, grad_weight=0.1):
    """Weighted squared error + a penalty on wrong spatial gradients (DeepTFUS paper, Eq. 5).
    The weight grows towards the focus, so the few bright voxels are not drowned out by the many dark ones."""
    w = torch.exp(alpha * (target - target.amax(dim=(1, 2, 3, 4), keepdim=True)))
    w = w / w.mean(dim=(1, 2, 3, 4), keepdim=True)
    loss = (w * (pred - target) ** 2).mean()
    for axis in (2, 3, 4):
        loss = loss + grad_weight / 3 * (torch.diff(pred, dim=axis) - torch.diff(target, dim=axis)).abs().mean()
    return loss


def score(pred, target, R):
    """Metrics of one prediction against k-Wave, using the reproduction's own function so that
    numbers are computed the same way. pred/target: R^3 arrays in log-normalised units."""
    if str(EXT / "deeptfus") not in sys.path:
        sys.path.insert(0, str(EXT / "deeptfus"))
    from eval import per_sample_metrics                                         # external/deeptfus/eval.py
    return per_sample_metrics(np.asarray(pred, np.float32), np.asarray(target, np.float32),
                              voxel_size_mm=0.5 * 256 / R)


KEYS = ("relative_l2", "focal_position_error_mm", "max_pressure_error", "focal_pressure_error", "focal_iou_fwhm")


def summarise(rows):
    """Median of each headline metric over a list of per-sample dicts."""
    return {k: float(np.median([r[k] for r in rows])) for k in KEYS if rows and k in rows[0]}
