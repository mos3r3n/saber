#!/usr/bin/env python3
"""Train an autoencoder whose decoder Jacobian models background error (B).

    B = G(xb) * Bz * G(xb)^T,   G = dD/dz at z = E(xb)

Forecast error is sampled by ensemble perturbations, member minus ensemble mean at the same
time, as in the ensemble part of a hybrid B.

Designed for a short ensemble archive (e.g. 1 month, 32 members, 6-hourly).
Both halves are "linear EOF path + neural correction". The EOF path is fitted first
and the correction starts at zero, so training starts from EOF skill and the saved
model is never worse than EOFs on the validation block.

INPUT FILES (in --data)
  states.npy  float32 [time, member, channel, y, x]
              BACKGROUND FORECASTS (e.g. 6-h), not analyses, already
              interpolated from the model mesh to the regular network grid.
              y and x must be divisible by DOWN (below). Channels = every variable/level.
  static.npy  float32 [n_static, y, x]   terrain, land mask, ... scaled to ~[-1, 1]

STEPS (run in this order)
  python train_ae_b.py stats --data DIR --out RUN
  python train_ae_b.py train --data DIR --out RUN
  python train_ae_b.py bz    --data DIR --out RUN
  python train_ae_b.py check --data DIR --out RUN
  python train_ae_b.py export --data DIR --out RUN

The network is convolutional, so `stats` and `train` may use a LARGER area than the
analysis domain: give them --data BIG, then give bz, check and export --data RECT with
the same --out. Both must have the same times, spacing and channels.

The time axis is split into contiguous blocks (train | gap | val | gap | test),
never at random, because neighbouring cycles contain nearly the same weather.
"""
import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import jvp, vjp

DOWN = 4  # total downsampling factor (2, 4 or 8); 4 keeps finer detail for convection


# ---------------------------------------------------------------- network
class ChannelNorm(nn.Module):
    """LayerNorm over channels at each point.

    GroupNorm/BatchNorm average over space, so a network trained on crops would
    behave differently on the full domain. This one does not.
    """
    def __init__(self, c):
        super().__init__()
        self.norm = nn.LayerNorm(c)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def conv(ci, co, k=3, stride=1):
    return nn.Conv2d(ci, co, k, stride, k // 2, padding_mode="replicate")


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(ChannelNorm(c), nn.GELU(), conv(c, c),
                               ChannelNorm(c), nn.GELU(), conv(c, c))

    def forward(self, x):
        return x + self.f(x)


class Encoder(nn.Module):
    plain = False                                        # True: EOF model, the network is skipped

    def __init__(self, nc, ns, width, nz):
        super().__init__()
        self.eof = nn.Conv2d(nc * DOWN ** 2, nz, 1, bias=False)
        self.post = nn.Conv2d(nz, nz, 1, bias=False)     # whitening, set by `bz`
        nn.init.dirac_(self.post.weight)
        self.post.weight.requires_grad_(False)
        layers = [conv(nc + ns, width), Res(width)]
        for _ in range(int(math.log2(DOWN))):
            layers += [conv(width, width, 3, 2), Res(width)]
        layers += [Res(width), conv(width, nz, 1)]
        nn.init.zeros_(layers[-1].weight)
        nn.init.zeros_(layers[-1].bias)
        self.net = nn.Sequential(*layers)

    def forward(self, x, s):
        z = self.eof(F.pixel_unshuffle(x, DOWN))
        return self.post(z if self.plain else z + self.net(torch.cat([x, s], 1)))


class Decoder(nn.Module):
    """No skip connections from the encoder: everything passes through z."""
    plain = False

    def __init__(self, nc, ns, width, nz, overlap=1):
        super().__init__()
        # overlap 3: every block also sees the 8 neighbouring latent points, see fit_overlap
        self.eof = nn.Conv2d(nz, nc * DOWN ** 2, overlap, padding=overlap // 2,
                             padding_mode="replicate", bias=False)
        self.pre = nn.Conv2d(nz, nz, 1, bias=False)      # inverse of encoder.post
        nn.init.dirac_(self.pre.weight)
        self.pre.weight.requires_grad_(False)
        self.inp = nn.Sequential(conv(nz + ns, width, 1), Res(width), Res(width))
        self.up = nn.ModuleList(
            nn.Sequential(nn.Upsample(scale_factor=2.0, mode="bilinear", align_corners=False),
                          conv(width, width), Res(width))
            for _ in range(int(math.log2(DOWN))))
        self.mix = conv(width + ns, width)
        self.out = nn.Sequential(Res(width), conv(width, nc, 1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, z, s):
        z = self.pre(z)
        if self.plain:
            return F.pixel_shuffle(self.eof(z), DOWN)
        h = self.inp(torch.cat([z, F.avg_pool2d(s, DOWN)], 1))
        for up in self.up:
            h = up(h)
        return F.pixel_shuffle(self.eof(z), DOWN) + self.out(self.mix(torch.cat([h, s], 1)))


# ---------------------------------------------------------------- data
def splits(nt, gap):
    """Contiguous 70/15/15 blocks separated by `gap` cycles."""
    use = nt - 2 * gap
    if use < 6:
        raise SystemExit(f"Only {nt} times: too few for gap={gap}")
    ntr, nva = int(round(0.70 * use)), max(1, int(round(0.15 * use)))
    a, b = ntr + gap, ntr + gap + nva
    return {"train": range(0, ntr), "val": range(a, b), "test": range(b + gap, nt)}


class Data:
    def __init__(self, a, need_stats=True, one_time=False):
        self.x = np.load(os.path.join(a.data, "states.npy"), mmap_mode="r")
        self.s = torch.from_numpy(np.load(os.path.join(a.data, "static.npy")).astype("f4"))
        self.nt, self.nm, self.nc, self.ny, self.nx = self.x.shape
        if self.ny % DOWN or self.nx % DOWN:
            raise SystemExit(f"y and x must be divisible by {DOWN}")
        self.split = None if one_time else splits(self.nt, a.gap)
        self.xm = self.ensemble_mean(a.data)
        self.unbias = self.nm / (self.nm - 1)        # E[(x_m - mean)^2] = (N - 1) / N * variance
        self.dev = a.device
        if need_stats:
            st = np.load(os.path.join(a.out, "stats.npz"))
            self.mean = torch.from_numpy(st["mean"])[:, None, None]
            self.std = torch.from_numpy(st["std"])[:, None, None]
            # background error std in NORMALIZED units, per channel
            self.err = torch.from_numpy(st["err"])[None, :, None, None].to(self.dev)
            # error units of the EOFs: a single-level variable is one channel among hundreds
            # and would hardly count, so its variance is multiplied by --surface-weight
            self.eof_err = self.err.clone()
            if a.surface_weight != 1:
                for _, i, n in grid_info(a, self)[1]:
                    if n == 1:
                        self.eof_err[:, i] /= math.sqrt(a.surface_weight)

    def ensemble_mean(self, folder):
        """ensmean.npy [time, channel, y, x], made on first use."""
        f, src = os.path.join(folder, "ensmean.npy"), os.path.join(folder, "states.npy")
        shape = (self.nt,) + self.x.shape[2:]
        if os.path.exists(f) and os.path.getmtime(f) >= os.path.getmtime(src):
            m = np.load(f, mmap_mode="r")
            if m.shape == shape:
                return m
        print("computing the ensemble mean of every time ...", flush=True)
        out = np.lib.format.open_memmap(f + ".tmp", "w+", "f4", shape)
        for t in range(self.nt):
            out[t] = np.array(self.x[t], dtype="f8").mean(0)
        out.flush()
        del out
        os.replace(f + ".tmp", f)
        return np.load(f, mmap_mode="r")

    def state(self, t, m, box=None):
        """Normalized member m, or the ensemble mean if m is None."""
        j, i, n = box if box else (0, 0, None)
        sl = (slice(j, j + n), slice(i, i + n)) if n else (slice(None), slice(None))
        x = self.xm[(t, slice(None)) + sl] if m is None else self.x[(t, m, slice(None)) + sl]
        return (torch.from_numpy(np.array(x, dtype="f4")) - self.mean) / self.std

    def static(self, box=None):
        if box is None:
            return self.s
        j, i, n = box
        return self.s[:, j:j + n, i:i + n]

    def batch(self, items):
        """items: (time, member, about_mean, box) -> xb, dx, static.

        about_mean False: xb = member, dx = mean - member. The member plays the background and
                          dx is the correction of its error, as in an analysis.
        about_mean True:  xb = mean, dx = member - mean. The same perturbation, other sign.
        """
        x = torch.stack([self.state(t, m, b) for t, m, _, b in items])
        c = torch.stack([self.state(t, None, b) for t, _, _, b in items])
        am = torch.tensor([q[2] for q in items])[:, None, None, None]
        xb, x2 = torch.where(am, c, x), torch.where(am, x, c)
        s = torch.stack([self.static(b) for *_, b in items])
        return xb.to(self.dev), (x2 - xb).to(self.dev), s.to(self.dev)


def perturbations(d, name, per_time):
    """Full-domain perturbations; with fewer than all members, rotate through them."""
    k = min(per_time, d.nm)
    return [(t, (t * k + m) % d.nm, False, None) for t in d.split[name] for m in range(k)]


def models(a, d, load="final.pt"):
    enc = Encoder(d.nc, d.s.shape[0], a.width, a.latent)
    dec = Decoder(d.nc, d.s.shape[0], a.width, a.latent, a.overlap)
    if load:
        ck = torch.load(os.path.join(a.out, load), map_location="cpu", weights_only=True)
        enc.load_state_dict(ck["enc"])
        dec.load_state_dict(ck["dec"])
        enc.plain = dec.plain = getattr(a, "eof_only", False)
    return enc.to(a.device), dec.to(a.device)


# ---------------------------------------------------------------- steps
def cmd_stats(a):
    d = Data(a, need_stats=False)
    n, s1, s2, e2 = 0, 0.0, 0.0, 0.0
    for t in d.split["train"]:                       # training block only
        x = np.array(d.x[t], dtype="f8")
        if not np.isfinite(x).all():
            raise SystemExit(f"Missing or non-finite values at time index {t}")
        s1, s2, n = s1 + x.mean((0, 2, 3)), s2 + (x ** 2).mean((0, 2, 3)), n + 1
        e2 = e2 + x.var(0, ddof=1).mean((1, 2))
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0))
    if (std == 0).any():
        raise SystemExit(f"Constant channels, remove them: {np.where(std == 0)[0].tolist()}")
    err = np.sqrt(e2 / n) / std
    err = np.maximum(err, 0.05 * np.median(err))     # stop near-zero-error channels dominating
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, "stats.npz"), mean=mean.astype("f4"),
             std=std.astype("f4"), err=err.astype("f4"))
    comp = d.nc * DOWN ** 2 / a.latent
    print({k: (v[0], v[-1], len(v)) for k, v in d.split.items()}, "(first, last, count)")
    print(f"channels={d.nc} members={d.nm} grid={d.ny}x{d.nx} compression={comp:.0f}x")


def patches(x):
    return F.pixel_unshuffle(x, DOWN).permute(0, 2, 3, 1).flatten(0, 2)


def fit_eof(a, d):
    """EOFs of DOWNxDOWN-point, all-channel blocks of training increments (error units)."""
    rng, rows = np.random.default_rng(1), []
    tr = perturbations(d, "train", d.nm)
    tr = [tr[q] for q in rng.permutation(len(tr))[:400]]
    take = math.ceil(max(4 * a.latent, a.eof_samples) / len(tr))
    for p in tr:
        x = patches(d.batch([p])[1] / d.eof_err) * math.sqrt(d.unbias)
        rows.append(x[torch.randperm(len(x), device=x.device)[:take]].cpu())
    X = torch.cat(rows)
    if min(X.shape) < a.latent:
        raise SystemExit("--latent is larger than the data supports; reduce it")
    _, sv, V = torch.svd_lowrank(X, q=a.latent, niter=4)
    print(f"EOF start: {a.latent} modes hold {float((sv**2).sum() / (X**2).sum()):.1%} of variance")
    return V, (sv / math.sqrt(len(X))).clamp_min(1e-6)


def set_eof(enc, dec, d, V, sd):
    e = d.eof_err[0, :, 0, 0].cpu().repeat_interleave(DOWN ** 2)      # pixel_unshuffle order
    with torch.no_grad():
        enc.eof.weight.copy_((V / sd / e[:, None]).T[..., None, None])
        dec.eof.weight.zero_()
        k = dec.eof.weight.shape[-1] // 2
        dec.eof.weight[:, :, k, k] = V * sd * e[:, None]


def fit_overlap(a, d, enc, dec):
    """Replace the block-by-block EOF reconstruction by the best linear one that also uses the
    neighbouring latent points (least squares). This removes most of the steps between blocks."""
    k = dec.eof.weight.shape[-1]
    rng = np.random.default_rng(2)
    tr = perturbations(d, "train", d.nm)
    tr = [tr[q] for q in rng.permutation(len(tr))[:400]]
    zz = zx = 0.0
    with torch.no_grad():
        for p in tr:
            dx = d.batch([p])[1]
            z = enc.eof(F.pixel_unshuffle(dx, DOWN))
            z = F.unfold(F.pad(z, (k // 2,) * 4, mode="replicate"), k)[0].double()    # [c k k, cell]
            y = patches(dx / d.eof_err).double()
            zz, zx = zz + z @ z.T, zx + z @ y
        ridge = 1e-4 * zz.diagonal().mean() * torch.eye(len(zz), dtype=zz.dtype, device=zz.device)
        w = torch.linalg.solve(zz + ridge, zx).T                                  # [out, c k k]
        e = d.eof_err[0, :, 0, 0].repeat_interleave(DOWN ** 2).double()
        dec.eof.weight.copy_((w * e[:, None]).reshape(dec.eof.weight.shape))
    print(f"decoder uses {k}x{k} latent points, fitted to {len(tr)} perturbations")


def losses(enc, dec, d, xb, dx, s):
    zb = enc(xb, s)
    dz = enc(xb + dx, s) - zb
    rec, inc = jvp(lambda z: dec(z, s), (zb,), (dz,))
    return (((rec - xb) / d.err) ** 2).mean(), (((inc - dx) / d.err) ** 2).mean() * d.unbias


def cmd_train(a):
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    d = Data(a)
    enc, dec = models(a, d, load=None)
    set_eof(enc, dec, d, *fit_eof(a, d))
    if a.overlap > 1:
        fit_overlap(a, d, enc, dec)
    lin = [enc.eof.weight, dec.eof.weight]
    net = [p for m in (enc.net, dec.inp, dec.up, dec.mix, dec.out) for p in m.parameters()]
    params = lin + net
    print(f"parameters: {sum(p.numel() for p in params) / 1e6:.2f} M")
    opt = torch.optim.AdamW([{"params": net, "weight_decay": a.wd},
                             {"params": lin, "weight_decay": 0.0, "lr": a.lr * 0.05}], lr=a.lr)
    total = max(1, a.steps)
    warm = max(1, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(
        (k + 1) / warm, 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * k / total))))
    crop = min(a.crop, d.ny, d.nx) // DOWN * DOWN
    val = perturbations(d, "val", 2)

    def validate():
        with torch.no_grad():
            r = [[float(v) for v in losses(enc, dec, d, *d.batch([p]))] for p in val]
        return np.mean(r, 0)

    def save():
        torch.save({"enc": enc.state_dict(), "dec": dec.state_dict()},
                   os.path.join(a.out, "best.pt"))
        with open(os.path.join(a.out, "config.json"), "w") as fh:
            json.dump({"width": a.width, "latent": a.latent, "eof_only": a.steps == 0,
                   "surface_weight": a.surface_weight, "overlap": a.overlap}, fh)

    start = best = validate()[1]
    save()
    print(f"step      0  val inc {best:.4f}  <- EOF baseline")
    bad = 0
    for k in range(a.steps):
        items = []
        for _ in range(a.batch):
            box = (int(rng.integers(0, d.ny - crop + 1)),
                   int(rng.integers(0, d.nx - crop + 1)), crop)
            items.append((int(rng.choice(d.split["train"])), int(rng.integers(d.nm)),
                          bool(rng.integers(2)), box))
        ls, li = losses(enc, dec, d, *d.batch(items))
        opt.zero_grad()
        (a.state_weight * ls + li).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if (k + 1) % a.eval_every == 0 or k + 1 == total:
            vs, vi = validate()
            print(f"step {k+1:6d}  train inc {li.item():.4f}  val inc {vi:.4f}  "
                  f"val state {vs:.2f}", flush=True)
            if vi < best:
                best, bad = vi, 0
                save()
            else:
                bad += 1
                if bad >= a.patience:
                    print("early stop: validation no longer improving")
                    break
    if a.steps == 0:
        print("--steps 0: saved the plain EOF model, no network training")
        return
    print(f"validation increment loss: EOF {start:.4f} -> best {best:.4f} "
          f"(1 = no skill, 0 = perfect)")
    if best > 0.97 * start:
        print("WARNING: almost no gain over EOFs; prefer the EOF model or get more data")


def latent_stats(d, enc, name):
    var, cov, nb, n = 0.0, 0.0, 0.0, 0
    with torch.no_grad():
        for p in perturbations(d, name, d.nm):
            xb, dx, s = d.batch([p])
            dz = ((enc(xb + dx, s) - enc(xb, s)) * math.sqrt(d.unbias))[0].double().cpu()
            f = dz.flatten(1)
            var, cov, n = var + dz ** 2, cov + f @ f.T / f.shape[1], n + 1
            nb = nb + (dz[:, :, 1:] * dz[:, :, :-1]).mean((1, 2))
    return var / n, cov / n, nb / n, n


def cmd_bz(a):
    """Rotate the latent space so channels are uncorrelated with unit variance.

    After this, Bz = identity is the pooled estimate, and bz_std.npy adds a damped
    local variation. The rotation is stored inside the encoder and decoder.
    """
    d = Data(a)
    enc, dec = models(a, d, "best.pt")
    _, cov, _, n = latent_stats(d, enc, "train")
    cov = cov + 1e-6 * cov.diagonal().mean() * torch.eye(len(cov), dtype=cov.dtype)
    L = torch.linalg.cholesky(cov)
    with torch.no_grad():
        enc.post.weight.copy_(torch.linalg.inv(L).float()[..., None, None])
        dec.pre.weight.copy_(L.float()[..., None, None])
    torch.save({"enc": enc.state_dict(), "dec": dec.state_dict()}, os.path.join(a.out, "final.pt"))
    var, cov, nb, _ = latent_stats(d, enc, "train")
    vval, _, _, _ = latent_stats(d, enc, "val")
    bz = a.local_weight * var + (1 - a.local_weight) * var.mean((1, 2), keepdim=True)
    np.save(os.path.join(a.out, "bz_std.npy"), bz.sqrt().numpy().astype("f4"))
    off = (cov - torch.diag(cov.diagonal())).abs().max()
    print(f"Bz from {n} perturbations; max channel correlation after rotation {float(off):.1e}")
    print(f"val/train latent variance ratio {float(vval.mean() / var.mean()):.2f} (want about 1)")
    c = nb / cov.diagonal()
    print(f"correlation between neighbouring latent points: mean |r| {float(c.abs().mean()):.2f}")
    if c.abs().mean() > 0.2:
        print("NOTE: a diagonal Bz ignores this; run `corr` before `export`")


class Bands:
    """Power of horizontal fields in one-octave wavelength bands (2-4 dx, 4-8 dx, ...).

    The domain mean is removed and a Hann window applied, because a regional field is not
    periodic. Numbers near the domain size are therefore only indicative.
    """
    def __init__(self, ny, nx, dev):
        wy = torch.hann_window(ny, periodic=False, device=dev)
        wx = torch.hann_window(nx, periodic=False, device=dev)
        self.w = wy[:, None] * wx
        ky, kx = torch.fft.fftfreq(ny, device=dev), torch.fft.rfftfreq(nx, device=dev)
        k = (ky[:, None] ** 2 + kx ** 2).sqrt()
        self.n = max(1, int(math.log2(min(ny, nx))) - 1)
        lam = 1 / k.clamp_min(1e-9)                                   # wavelength / dx
        self.idx = (torch.log2(lam).floor().long() - 1).clamp(0, self.n - 1)
        self.weight = torch.full_like(k, 2.0)                         # rfft keeps half
        self.weight[:, 0] = 1.0
        if nx % 2 == 0:
            self.weight[:, -1] = 1.0
        self.weight[0, 0] = 0.0
        self.edges = [2 ** (b + 1) for b in range(self.n + 1)]

    def __call__(self, x):
        """[1, c, y, x] -> power [c, band]"""
        x = x[0] - x[0].mean((1, 2), keepdim=True)
        p = torch.fft.rfft2(x * self.w).abs() ** 2 * self.weight
        out = torch.zeros(len(p), self.n, device=p.device, dtype=p.dtype)
        return out.index_add_(1, self.idx.flatten(), p.flatten(1))


def grid_info(a, d):
    """Grid spacing [km] (None if unknown) and [(variable name, first channel, count)]."""
    f = os.path.join(a.data, "grid.json")
    if not os.path.exists(f):
        return None, [("all", 0, d.nc)]
    with open(f) as fh:
        g = json.load(fh)
    n = [g["levels"]] * (len(g["channels"]) - 1) + [1]
    if sum(n) != d.nc:
        raise SystemExit("grid.json does not match the number of channels in states.npy")
    first = np.cumsum([0] + n[:-1])
    return (g["dx"] / 1000 if "dx" in g else None,
            [(v, int(i), c) for v, i, c in zip(g["channels"], first, n)])


def hot_spot(q, size):
    """Largest small-scale increment energy averaged over a size x size box, and its corner."""
    e = ((q - F.avg_pool2d(q, size // 2 + 1, 1, size // 4, count_include_pad=False)) ** 2
         ).mean(1, keepdim=True)
    r = size // 4                                    # one-sided averages at the domain edge
    inner = torch.zeros_like(e)                      # would let large-scale gradients in
    inner[..., r:-r, r:-r] = 1.0
    e = e * inner
    m = F.avg_pool2d(e, size, 1)[0, 0]
    k = int(m.argmax())
    return float(m.max()), k // m.shape[1], k % m.shape[1]


def cmd_check(a):
    d = Data(a)
    enc, dec = models(a, d)
    V = fit_eof(a, d)[0].to(a.device)
    bz = torch.from_numpy(np.load(os.path.join(a.out, "bz_std.npy")))[None].to(a.device)
    corr, scale = load_correlation(a, d)[0].to(a.device), 1.0
    if os.path.exists(os.path.join(a.out, "flow.npz")):
        s_, _ = load_flow(a)
        clim, hours = variance_climate(a, d)
        bz = s_["bz"].to(a.device)
        scale = grid_std(target_variance(clim, hours, None, None, s_), s_["unit"], d).to(a.device)
    dx_km, variables = grid_info(a, d)
    bands = Bands(d.ny, d.nx, a.device)
    box = min(8 * DOWN, d.ny, d.nx) // 4 * 4
    pairs = perturbations(d, "test", 8)
    if a.case:
        t, m = a.case
        if t not in d.split["test"]:
            print(f"WARNING: time {t} is outside the test block {d.split['test']}: "
                  "the network may have been trained on it")
        if not (0 <= t < d.nt and 0 <= m < d.nm):
            raise SystemExit("--case TIME MEMBER: index out of range")

    def reconstruct(xb, dx, s):
        """Increment after the autoencoder and after EOFs, plus the linearization."""
        zb = enc(xb, s)
        f = lambda z: dec(z, s)
        P = patches(dx / d.eof_err) @ V @ V.T
        P = P.reshape(1, d.ny // DOWN, d.nx // DOWN, -1).permute(0, 3, 1, 2)
        return (jvp(f, (zb,), (enc(xb + dx, s) - zb,))[1], F.pixel_shuffle(P, DOWN) * d.eof_err,
                f, zb)

    ae = eof = tot = fake = 0.0
    pw = {k: 0.0 for k in ("truth", "ae", "eof", "ae_err", "eof_err")}
    strong = np.zeros(3)
    case = (-1.0, None, None)
    with torch.no_grad():
        for p in pairs:
            xb, dx, s = d.batch([p])
            inc, ine, f, zb = reconstruct(xb, dx, s)
            ae += ((inc - dx) ** 2).mean((0, 2, 3))
            eof += ((ine - dx) ** 2).mean((0, 2, 3))
            tot += (dx ** 2).mean((0, 2, 3))
            fake += ((scale * jvp(f, (zb,), (bz * corr(torch.randn_like(zb)),))[1]) ** 2).mean((0, 2, 3))
            q, qa, qe = dx / d.err, inc / d.err, ine / d.err
            for k, v in zip(pw, (q, qa, qe, qa - q, qe - q)):
                pw[k] = pw[k] + bands(v).double().cpu().numpy()
            # the 1% of latent cells with the largest increments: convection, fronts
            c = torch.stack([F.avg_pool2d((v ** 2).mean(1, keepdim=True), DOWN).flatten()
                             for v in (q, qa - q, qe - q)])
            top = c[0].topk(max(1, c.shape[1] // 100)).indices
            strong += c[:, top].sum(1).double().cpu().numpy()
            if not a.case:
                e, j, i = hot_spot(q, box)
                if e > case[0]:
                    case = (e, p, (j, i))

        e2 = d.err[0, :, 0, 0] ** 2
        rms = lambda num, den, sl=slice(None): math.sqrt(
            float((num / e2)[sl].sum() / (den / e2)[sl].sum()))
        ra, re = rms(ae, tot), rms(eof, tot)
        print("TEST increment error ratio (rms, 0 = perfect, 1 = no skill)")
        print(f"  {'':38s} autoencoder   EOF, same latent size")
        print(f"  {'all channels':38s} {ra:8.3f}     {re:8.3f}")
        if len(variables) > 1:
            for v, i0, n in variables:
                sl = slice(i0, i0 + n)
                print(f"  {v:38s} {rms(ae, tot, sl):8.3f}     {rms(eof, tot, sl):8.3f}")
        ta, te = math.sqrt(strong[1] / strong[0]), math.sqrt(strong[2] / strong[0])
        print(f"  {'strongest 1% of cells':38s} {ta:8.3f}     {te:8.3f}")
        r, sp = (ae / tot).sqrt().cpu().numpy(), (fake / (tot * d.unbias)).sqrt().cpu().numpy()
        print(f"  worst channels: {[(int(c), round(float(r[c]), 2)) for c in np.argsort(-r)[:5]]}")

        unit, h = ("km", dx_km) if dx_km else ("dx", 1)
        sq = {k: v.sum(0) for k, v in pw.items()}
        print("By wavelength: error ratio as above; amplitude kept: 1 = right, <1 = too smooth")
        print(f"  {'wavelength [' + unit + ']':>18s}  share of   error ratio     amplitude kept")
        print(f"  {'':>18s}  variance    AE     EOF       AE     EOF")
        share = sq["truth"] / sq["truth"].sum()
        for b in range(bands.n):
            g = lambda k: math.sqrt(sq[k][b] / max(sq["truth"][b], 1e-30))
            hi = f"{bands.edges[b + 1] * h:g}" if b < bands.n - 1 else "domain"
            print(f"  {f'{bands.edges[b] * h:g} - ' + hi:>18s}  {share[b]:7.1%}  "
                  f"{g('ae_err'):6.2f}  {g('eof_err'):6.2f}   {g('ae'):6.2f}  {g('eof'):6.2f}")
        print(f"Spread ratio, B sample / ensemble (want about 1): median {np.median(sp):.2f}, "
              f"range {sp.min():.2f}-{sp.max():.2f}")
        if ra > 0.97 * re and not getattr(a, "eof_only", False):
            print("NOTE: the network does not clearly beat EOFs on independent times; prefer the "
                  "EOF model (rerun train with --steps 0, then bz, corr, flow, check, export)")
        np.savez(os.path.join(a.out, "check.npz"), increment_error=r,
                 increment_error_eof=(eof / tot).sqrt().cpu().numpy(), spread_ratio=sp,
                 band_edges=np.array(bands.edges) * h, **{f"power_{k}": v for k, v in pw.items()})

        # One case in detail
        p = (*a.case, False, None) if a.case else case[1]
        xb, dx, s = d.batch([p])
        inc, ine = reconstruct(xb, dx, s)[:2]
        j, i = hot_spot(dx / d.err, box)[1:]
        show_case(a, d, p, (j, i, box), dx, inc, ine, variables, dx_km)

    # Adjoint test in float64: <G dz, w> = <dz, G^T w>
    dec64, xb64, s64 = dec.double(), xb.double(), s.double()
    zb = enc.double()(xb64, s64).detach()
    f = lambda z: dec64(z, s64)
    dz, w = torch.randn_like(zb), torch.randn_like(xb64)
    lhs = (jvp(f, (zb,), (dz,))[1] * w).sum()
    rhs = (dz * vjp(f, zb)[1](w)[0]).sum()
    print(f"Adjoint relative error {abs(((lhs - rhs) / lhs).item()):.1e} (want < 1e-10)")


def show_case(a, d, p, where, dx, inc, ine, variables, dx_km):
    """Numbers and maps for one perturbation (member minus mean), with the box of strongest small scales."""
    j, i, n = where
    std = d.std[:, 0, 0].numpy()[:, None, None]
    full = [-v[0].cpu().numpy() * std for v in (dx, inc, ine)]    # physical, member - mean
    up = a.case_level                                # counted from the ground; data are top first
    if up < 0 or all(up >= c for _, _, c in variables if c > 1):
        raise SystemExit("--case-level is outside the model levels")
    use = [v for v in variables if v[2] == 1 or up < v[2]]
    chans = [i0 if c == 1 else i0 + c - 1 - up for _, i0, c in use]
    names = [v if c == 1 else f"{v}, level {up}" for v, _, c in use]
    print(f"CASE time {p[0]}, member {p[1]} minus ensemble mean, box y {j}:{j + n} x {i}:{i + n} "
          f"({'given by --case' if a.case else 'strongest small scales in the test block'})")
    print(f"  {'in the box':38s} largest value                error ratio")
    print(f"  {'':38s}  truth      AE       EOF        AE    EOF")
    for c, v in zip(chans, names):
        t, x, e = (u[c, j:j + n, i:i + n] for u in full)
        k = np.unravel_index(np.abs(t).argmax(), t.shape)                # same point for all
        q = lambda y: math.sqrt(((y - t) ** 2).mean() / max((t ** 2).mean(), 1e-30))
        print(f"  {v:38s} {t[k]:8.3g} {x[k]:8.3g} {e[k]:8.3g}     {q(x):5.2f}  {q(e):5.2f}")
    np.savez(os.path.join(a.out, "case.npz"), time_member=p[:2], box=where, channels=chans,
             truth=full[0][chans], autoencoder=full[1][chans], eof=full[2][chans])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not found: no map drawn, fields are in case.npz")
        return
    h = dx_km or 1
    ext = [0, d.nx * h, 0, d.ny * h]
    fig, ax = plt.subplots(len(chans), 4, figsize=(13, 3 * len(chans) + 0.6), squeeze=False,
                           sharex=True, sharey=True, constrained_layout=True)
    for nrow, (row, c, v) in enumerate(zip(ax, chans, names)):
        t, x, e = (u[c] for u in full)
        lim = float(np.percentile(np.abs(t), 99.5)) or 1.0
        for q, y, title in zip(row, (t, x, e, x - t), ("Member - mean", "Autoencoder", "EOF",
                                                       "Autoencoder error")):
            im = q.imshow(y, origin="lower", extent=ext, cmap="RdBu_r", vmin=-lim, vmax=lim)
            q.add_patch(plt.Rectangle((i * h, j * h), n * h, n * h, fill=False, lw=1.2))
            if nrow == 0:
                q.set_title(title)
        row[0].set_ylabel(v)
        fig.colorbar(im, ax=list(row), shrink=0.85)
    fig.supxlabel("km" if dx_km else "grid cells")
    fig.savefig(os.path.join(a.out, "case.png"), dpi=130)
    print(f"  wrote {os.path.join(a.out, 'case.png')}")


def edge_taper(ny, nx, dx, width):
    """1 inside, falling smoothly to 0 at the grid edge over `width` metres."""
    def ramp(n):
        i = torch.arange(n, dtype=torch.float64)
        dist = (torch.minimum(i, n - 1 - i) + 0.5) * dx
        return 0.5 * (1 - torch.cos(math.pi * (dist / width).clamp(max=1.0)))
    return (ramp(ny)[:, None] * ramp(nx)).float()[None, None]


# ---------------------------------------------------------------- horizontal correlation
class LatentCorrelation(nn.Module):
    """U: white noise -> latent field with unit variance and correlation U U^T.

    short [c, c, k, k]: links between channels, which reach only a few cells
    long  [c, 1, l, l]: the correlation of every channel with itself, far reaching
    mix   [c, c]:       makes the channels exactly uncorrelated at the same point
    Splitting it this way keeps long distances affordable. short None: channels independent.
    """
    def __init__(self, short, long, mix, ny, nx):
        super().__init__()
        c, self.pad = len(long), long.shape[-1] // 2
        short = torch.eye(c, dtype=long.dtype)[..., None, None] if short is None else short
        self.wide = self.pad + short.shape[-1] // 2
        self.register_buffer("short", short.float())
        self.register_buffer("long", long.float())
        self.register_buffer("mix", mix.float()[..., None, None])
        # variance near the edges, from the squared product of the two convolutions
        n = 2 * self.wide + 1
        fl = torch.fft.rfft2(long[:, 0].float(), s=(n, n))
        fs = torch.stack([torch.fft.rfft2(s.float(), s=(n, n)) for s in short])
        g = torch.stack([(torch.fft.irfft2(fs[a] * fl[a], s=(n, n)) ** 2).sum(0) for a in range(c)])
        my, mx = ny + n - 1, nx + n - 1                         # correlation with a field of ones
        one = torch.fft.rfft2(torch.ones(ny, nx), s=(my, mx))
        var = torch.fft.irfft2(torch.fft.rfft2(g.flip(1, 2), s=(my, mx)) * one, s=(my, mx))
        var = var[None, :, self.wide:self.wide + ny, self.wide:self.wide + nx]
        self.register_buffer("scale", var.clamp_min(1e-6).rsqrt())

    def forward(self, w):
        y = F.conv2d(w, self.short, padding=self.wide)
        y = F.conv2d(y, self.long, groups=self.long.shape[0])
        return F.conv2d(y * self.scale, self.mix)


def load_correlation(a, d):
    """U from corr.npz (identity if there is none) and its kind."""
    f = os.path.join(a.out, "corr.npz")
    if not os.path.exists(f):
        return nn.Identity(), "missing"
    if os.path.getmtime(f) < os.path.getmtime(os.path.join(a.out, "final.pt")):
        raise SystemExit("corr.npz is older than final.pt: run `corr` again")
    with np.load(f) as q:
        kind = str(q["chosen"]) if a.corr == "auto" else a.corr
        if kind != str(q["chosen"]) and kind != "none" and f"{kind}_long" not in q:
            raise SystemExit(f"corr.npz holds only '{q['chosen']}': run `corr` again")
        if kind == "none":
            return nn.Identity(), kind
        if "kernel" in q:                                         # file of an older version
            k = torch.from_numpy(q["kernel"])
            one = torch.ones(len(k), 1, 1, 1, dtype=k.dtype)
            parts = (None, k) if k.shape[1] == 1 else (k, one)
            mix = torch.eye(len(k), dtype=k.dtype)
        else:
            pre = f"{kind}_" if f"{kind}_long" in q else ""
            parts = [torch.from_numpy(q[pre + n]) if q[pre + n].size else None
                     for n in ("short", "long")]
            mix = torch.from_numpy(q[pre + "mix"])
        return LatentCorrelation(*parts, mix, d.ny // DOWN, d.nx // DOWN), kind


def lag_correlation(a, d, enc, bz, name, size):
    """Mean product of latent perturbations, [c, c, lag y, lag x] on a size x size FFT grid."""
    ly, lx = d.ny // DOWN, d.nx // DOWN
    acc, n = torch.zeros(size * (size // 2 + 1), a.latent, a.latent, dtype=torch.complex64), 0
    for t in d.split[name]:
        z = []
        for m in range(d.nm):
            xb, dx, s = d.batch([(t, m, False, None)])
            z.append((enc(xb + dx, s) - enc(xb, s))[0] / bz * math.sqrt(d.unbias))
        f = torch.fft.rfft2(torch.stack(z), s=(size, size)).flatten(2).permute(2, 1, 0)
        for i in range(0, len(f), 256):                                      # [k, c, c]
            acc[i:i + 256] += (f[i:i + 256] @ f[i:i + 256].conj().transpose(1, 2)).cpu()
        n += d.nm
    c = a.latent
    r = torch.stack([torch.fft.irfft2(acc[:, i].T.reshape(c, size, size // 2 + 1),
                                      s=(size, size)) for i in range(c)]) / n
    one = torch.fft.rfft2(torch.ones(ly, lx, dtype=torch.float64), s=(size, size))
    count = torch.fft.irfft2(one.abs() ** 2, s=(size, size)).round().clamp_min(1)
    return r / count.to(r.dtype)


def root_kernels(r, reach, link):
    """Kernels (short, long, mix) of a square root of the lag correlation r [c, c, y, x].

    r is damped by a Gaussian (0.8 at 0.4 reach, 0.25 at `reach`), which keeps a covariance a
    covariance. In spectral space r = P^(1/2) R P^(1/2), with P the spectra of the channels and R
    their coherence. P^(1/2) gives `long`, R^(1/2) gives `short`, cut at `link` cells. link None:
    channels independent.
    """
    c, size = r.shape[0], r.shape[-1]
    k = torch.fft.fftfreq(size, 1 / size)
    damp = torch.exp(-0.5 * (k[:, None] ** 2 + k ** 2) / (0.6 * reach) ** 2).to(r.dtype)
    shape = (size, size // 2 + 1)

    def window(s, h):                                   # [n, k] -> lags -h..h, [n, 2h+1, 2h+1]
        g = torch.fft.irfft2(s.reshape(-1, *shape), s=(size, size))
        return torch.roll(g, (h, h), (1, 2))[:, :2 * h + 1, :2 * h + 1]

    def spectrum(g):                                    # inverse of window up to a phase, [n, k]
        return torch.fft.rfft2(g, s=(size, size)).flatten(1)

    def unit(g):
        return g / g.pow(2).sum((1, 2), keepdim=True).sqrt()

    if link is None:
        own = torch.fft.rfft2(r.diagonal().permute(2, 0, 1) * damp).real.flatten(1)        # [c, k]
        lost = float(-own.clamp(max=0).sum() / own.clamp(min=0).sum())
        long = unit(window(own.clamp_min(0).sqrt().to(torch.complex64), reach)).double()[:, None]
        return (None, long.flip(2, 3).contiguous(), torch.eye(c, dtype=torch.float64)), lost
    s = torch.stack([torch.fft.rfft2(b * damp).flatten(1) for b in r]).permute(2, 0, 1).contiguous()
    own = torch.zeros(c, len(s))
    neg = pos = 0.0
    for i in range(len(s)):                              # one wavenumber at a time to save memory
        # first make the whole matrix a covariance, then split it: P and R must fit together
        w, v = torch.linalg.eigh((s[i] + s[i].conj().T) / 2)
        neg, pos = neg - float(w.clamp(max=0).sum()), pos + float(w.clamp(min=0).sum())
        q = v * w.clamp_min(1e-6 * float(w[-1].clamp_min(1e-12))).sqrt()
        own[:, i] = q.abs().pow(2).sum(1)
        q = q / own[:, i].sqrt()[:, None]
        w, v = torch.linalg.eigh(q @ q.conj().T)
        s[i] = (v * w.clamp_min(0).sqrt()) @ v.conj().T
    short = torch.stack([window(s[:, a].T, link) for a in range(c)])
    del s
    fs = torch.stack([spectrum(b) for b in short])                                       # [c, c, k]
    # `long` makes up for what cutting `short` changed in the spectrum of each channel
    long = window((own / fs.abs().pow(2).sum(1).clamp_min(1e-8)).sqrt().to(torch.complex64), reach)
    long = unit(long)
    # covariance at the same point of what the two convolutions give -> mix
    fl = spectrum(long)
    twice = torch.full(shape, 2.0)
    twice[:, 0] = 1.0
    if size % 2 == 0:
        twice[:, -1] = 1.0
    twice, cov = twice.flatten(), 0.0
    for i in range(fs.shape[2]):
        u = fs[:, :, i] * fl[:, i, None]
        cov = cov + (twice[i] * (u @ u.conj().T)).real.double()
    cov = cov / cov.diagonal().sqrt()[:, None] / cov.diagonal().sqrt()
    w, v = torch.linalg.eigh(cov)
    mix = (v * w.clamp_min(1e-6).rsqrt()) @ v.T
    # conv2d correlates instead of convolving, hence the flips
    return (short.double().flip(2, 3).contiguous(), long.double()[:, None].flip(2, 3).contiguous(),
            mix), neg / pos


def distance_correlation(q, lags):
    """[1, c, y, x] -> [c, lag]: products at a distance, mean of both directions, and variance."""
    q = q[0]
    out = [(q ** 2).mean((1, 2))]
    for k in lags:
        out.append(((q[:, :, k:] * q[:, :, :-k]).mean((1, 2))
                    + (q[:, k:] * q[:, :-k]).mean((1, 2))) / 2)
    return torch.stack(out, 1).double().cpu()


def seam(q):
    """Steps across the edges of latent cells against steps inside them, [2]."""
    g = (q[..., 1:] - q[..., :-1]) ** 2
    edge = torch.arange(g.shape[-1]) % DOWN == DOWN - 1
    return torch.stack([g[..., edge].mean(), g[..., ~edge].mean()]).double().cpu()


def cmd_corr(a):
    """Horizontal correlation of the latent errors, tested on independent times.

    Writes corr.npz, which `export` puts into the model file. Nothing else is changed.
    """
    d = Data(a)
    enc, dec = models(a, d)
    bz = torch.from_numpy(np.load(os.path.join(a.out, "bz_std.npy"))).to(a.device)
    ly, lx = d.ny // DOWN, d.nx // DOWN
    reach = min(a.reach, min(ly, lx) // 2 - 1)
    size = math.ceil((max(ly, lx) + reach + 1) / 8) * 8
    dx_km, variables = grid_info(a, d)
    h = dx_km or 1.0
    unit = "km" if dx_km else "dx"
    with torch.no_grad():
        print(f"latent correlation from {len(d.split['train'])} times x {d.nm} members ...", flush=True)
        r = lag_correlation(a, d, enc, bz, "train", size)
        own = r.diagonal().permute(2, 0, 1)                                  # [c, y, x]
        near = (own[:, 0, 1] + own[:, 1, 0]) / 2 / own[:, 0, 0]
        print(f"neighbour correlation of a channel with itself, {DOWN * h:g} {unit} apart: "
              f"min {near.min():.2f}, median {near.median():.2f}, max {near.max():.2f}; "
              f"negative in {int((near < -0.05).sum())} of {len(near)} channels")
        x1 = r[:, :, 0, 1]
        cross = float(1 - (x1.diagonal() ** 2).sum() / (x1 ** 2).sum())
        print(f"share of neighbour correlation that links different channels: {cross:.0%}")
        kernels = {}
        for name, link in (("channel", None), ("full", min(a.link, reach))):
            kernels[name], lost = root_kernels(r, reach, link)
            print(f"{name:8s} reach {reach * DOWN * h:g} {unit}"
                  + (f", links between channels {link * DOWN * h:g} {unit}" if link else "")
                  + f", negative part removed {lost:.1%}", flush=True)
            if lost > 0.1:
                print(f"WARNING: the {name} correlation had to be changed a lot, do not trust it")
        ops = {"none": lambda w: w}
        for name, g in kernels.items():
            ops[name] = LatentCorrelation(*g, ly, lx).to(a.device)

    def fields():
        torch.manual_seed(a.seed)
        for p in perturbations(d, "test", 8):
            xb, dx, s = d.batch([p])
            zb = enc(xb, s)
            f = lambda z: dec(z, s)
            c = math.sqrt(d.unbias)
            out = {"ensemble": dx * c, "resolved": jvp(f, (zb,), (enc(xb + dx, s) - zb,))[1] * c}
            w = torch.randn_like(zb)
            for n, op in ops.items():
                out[n] = jvp(f, (zb,), (op(w) * bz,))[1]
            yield out

    compare_samples(a, fields(), kernels, near, d, dx_km, variables)


def compare_samples(a, fields, kernels, near, d, dx_km, variables):
    """Samples of B against the ensemble on test times: scores, choice of the correlation, corr.npz.

    fields yields {"ensemble", "resolved", "none", "channel", "full"} -> [1, c, y, x] for every case;
    d has ny, nx, err [1, c, 1, 1] and std [c, 1, 1].
    """
    ops = ["none"] + list(kernels)
    h, unit = dx_km or 1.0, "km" if dx_km else "dx"
    with torch.no_grad():
        lags = [k for k in (1, 2, 4, 8, 12, 20, 32) if k < min(d.ny, d.nx) // 3]
        bands = Bands(d.ny, d.nx, a.device)
        names = ["ensemble", "resolved"] + ops
        pw, dc, sm = ({n: 0.0 for n in names} for _ in range(3))
        show = {}
        for out in fields:
            for n, v in out.items():
                q = v / d.err
                pw[n] = pw[n] + bands(q).sum(0).double().cpu()
                dc[n] = dc[n] + distance_correlation(q, lags)
                sm[n] = sm[n] + seam(q)
            show = show or {n: v[0].cpu() for n, v in out.items()}

    print("\nSamples of B against the ensemble, test times. 'resolved' = ensemble after encoder and "
          "decoder, the best that B can reach.")
    print("Amplitude relative to the ensemble, by wavelength (want: close to 'resolved')")
    print(f"  {'wavelength [' + unit + ']':>18s}" + "".join(f"{n:>10s}" for n in names[1:]))
    miss = {n: 0.0 for n in ops}
    for b in range(bands.n):
        hi = f"{bands.edges[b + 1] * h:g}" if b < bands.n - 1 else "domain"
        v = {n: math.sqrt(pw[n][b] / pw["ensemble"][b]) for n in names[1:]}
        for n in ops:
            miss[n] += abs(math.log(max(v[n], 1e-6) / max(v["resolved"], 1e-6))) / bands.n
        print(f"  {f'{bands.edges[b] * h:g} - ' + hi:>18s}" + "".join(f"{v[n]:10.2f}" for n in names[1:]))
    print("Step across latent-cell edges / step inside (want: as the ensemble)")
    print("  " + "  ".join(f"{n} {math.sqrt(sm[n][0] / sm[n][1]):.2f}" for n in names))
    print("Correlation at a distance (want: as the ensemble)")
    print(f"  {'':42s}" + "".join(f"{k * h:>7g}" for k in lags) + f"  {unit}")
    dist = {n: 0.0 for n in ops}
    count = 0
    for v, i0, n in variables:
        for up in ([0] if n == 1 else [0, n // 3, 2 * n // 3]):
            ch = i0 + n - 1 - up
            rr = {k: (dc[k][ch, 1:] / dc[k][ch, 0]).numpy() for k in names}
            tag = v if n == 1 else f"{v[:24]} {up}"
            for k in ["ensemble"] + list(ops):
                print(f"  {tag if k == 'ensemble' else '':30s}{k:>12s}"
                      + "".join(f"{q:7.2f}" for q in rr[k]))
            for k in ops:
                dist[k] += float(np.abs(rr[k] - rr["ensemble"]).mean())
            count += 1
    print("\nSummary, lower is better")
    step = {n: math.sqrt(sm[n][0] / sm[n][1]) for n in names}
    tile = {n: abs(math.log(step[n] / step["resolved"])) for n in ops}
    score = {n: miss[n] + dist[n] / count + tile[n] for n in ops}
    print(f"  {'':10s}{'amplitude error':>18s}{'correlation error':>20s}{'cell-edge error':>18s}"
          f"{'sum':>8s}")
    for n in ops:
        print(f"  {n:10s}{miss[n]:18.3f}{dist[n] / count:20.3f}{tile[n]:18.3f}{score[n]:8.3f}")
    best = min(score, key=score.get)
    if a.corr != "auto":
        best = a.corr
    print(f"chosen: {best}" + ("" if a.corr == "auto" else " (set by --corr)"))
    np.savez(os.path.join(a.out, "corr.npz"), chosen=best, near=near.numpy(), lags=np.array(lags) * h,
             **{f"{kind}_{n}": k.numpy().astype("f4") if k is not None else np.zeros(0)
                for kind, q in kernels.items() for n, k in zip(("short", "long", "mix"), q)},
             **{f"distance_{n}": dc[n].numpy() for n in names},
             **{f"power_{n}": pw[n].numpy() for n in names})
    show_samples(a, d, show, variables, h, unit)


# ---------------------------------------------------------------- size of the error
# B = S C S. C comes from the latent space and has the same variance everywhere. S is the standard
# deviation on the network grid, for every variable and level, and can change with the weather.
SMOOTH = (1, 2, 4, 8)                                  # radii tried for the variance [grid cells]
WIDEN, PATTERN = (0, 4, 8, 16), (0.0, 0.25, 0.5, 0.75, 1.0)                  # see static_variance


def smooth(x, sigma):
    """Gaussian average of [c, y, x], normalized at the edges."""
    r = 3 * sigma
    g = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=x.dtype, device=x.device) / sigma) ** 2)
    for k, p in ((g[None, None, :, None], (r, 0)), (g[None, None, None], (0, r))):
        x = (F.conv2d(x[:, None], k, padding=p)
             / F.conv2d(torch.ones_like(x[:1, None]), k, padding=p))[:, 0]
    return x


def hours_of_day(folder, nt):
    """Start hour of every time from times.txt (written by regrid_mpas.py), or zeros."""
    f = os.path.join(folder, "times.txt")
    if not os.path.exists(f):
        return [0] * nt
    with open(f) as fh:
        h = [int(q.split()[1].split("_")[1]) for q in fh if q.strip()]
    return h if len(h) == nt else [0] * nt


def members(d, t):
    return torch.stack([d.state(t, m) for m in range(d.nm)]).to(d.dev)


def variance_climate(a, d):
    """Mean ensemble variance of the training times: [1 + hours, c, y, x], first over all hours."""
    f = os.path.join(a.out, "clim_var.npz")
    if not (os.path.exists(f) and os.path.getmtime(f) > os.path.getmtime(os.path.join(a.out, "stats.npz"))):
        print("mean variance of the training times ...", flush=True)
        hod = hours_of_day(a.data, d.nt)
        hours = sorted({hod[t] for t in d.split["train"]})
        acc, n = torch.zeros(len(hours), d.nc, d.ny, d.nx, dtype=torch.float64), np.zeros(len(hours))
        for t in d.split["train"]:
            i = hours.index(hod[t])
            acc[i] += members(d, t).var(0, unbiased=True).cpu()
            n[i] += 1
        mean = acc.sum(0) / n.sum()
        acc = torch.cat([mean[None], acc / torch.from_numpy(n)[:, None, None, None]])
        acc = torch.stack([smooth(q.float(), 2) for q in acc])                    # sampling noise
        np.savez(f, var=acc.numpy(), hours=np.array(hours))
    with np.load(f) as q:
        return torch.from_numpy(q["var"]), [int(h) for h in q["hours"]]


def static_variance(v, s):
    """Error variance for a B that does not know the day, [c, y, x].

    The mean variance of the training times is smoothed over s["widen"] points, and its pattern is
    kept only to the part s["pattern"]; the rest is the mean of the area. Both were chosen on later times.
    """
    mean, x = v.mean((1, 2), keepdim=True), torch.zeros_like(v)
    for q in WIDEN:
        pick = s["widen"] == q
        if pick.any():
            x[pick] = smooth(v[pick], q) if q else v[pick]
    w = s["pattern"][:, None, None]
    return ((1 - w) * mean + w * x).clamp_min(1e-4 * mean)


def target_variance(clim, hours, hour, day, s):
    """Error variance [c, y, x] in normalized units. s: settings of flow.npz, one per channel.

    (1 - w) * [(1 - h) * mean of all hours + h * mean of this hour] + w * smoothed variance of the day
    """
    if hour is None and day is None:
        return static_variance(clim[0], s)
    v = clim[0]
    if hour in hours:
        h = s["hour"][:, None, None]
        v = (1 - h) * v + h * clim[1 + hours.index(hour)]
    if day is not None:
        w, x = s["day"][:, None, None], torch.zeros_like(v)
        for q in SMOOTH:
            pick = s["radius"] == q
            if pick.any():
                x[pick] = smooth(day[pick], q)
        v = (1 - w) * v + w * x
    return v.clamp_min(1e-4 * clim[0].mean((1, 2), keepdim=True))


def load_flow(a):
    with np.load(os.path.join(a.out, "flow.npz")) as q:
        if "radius" not in q:
            raise SystemExit("flow.npz is of an older version: run `flow` again")
        s = {n: torch.from_numpy(q[n]).float() for n in ("hour", "day", "radius", "unit", "bz")}
        old = "pattern" not in q                         # file made before `static_variance` existed
        s["widen"] = torch.zeros_like(s["day"]) if old else torch.from_numpy(q["widen"]).float()
        s["pattern"] = torch.ones_like(s["day"]) if old else torch.from_numpy(q["pattern"]).float()
        if old:
            print("NOTE: flow.npz has no settings for a static B; run `flow` again if you need one")
        return s, bool(q["use"])


def grid_std(v, unit, d):
    """S divided by the spread that the latent part has by itself, [1, c, y, x]."""
    return v.sqrt()[None] / unit.repeat(1, d.ny // DOWN, d.nx // DOWN)[None]


def cmd_flow(a):
    """Size of the error for every variable and level, with and without the ensemble of the day.

    One half of the members gives the variance, the other half of the same time tests it. The
    settings are chosen on validation times and reported on test times. Writes flow.npz.
    """
    d = Data(a)
    enc, dec = models(a, d)
    ly, lx = d.ny // DOWN, d.nx // DOWN
    corr = load_correlation(a, d)[0].to(a.device)
    clim, hours = variance_climate(a, d)
    clim = clim.to(a.device)
    hod = hours_of_day(a.data, d.nt)
    var = lambda z: z.var(0, unbiased=True)

    # spread of the latent part by itself. It repeats from cell to cell: [c, DOWN, DOWN]
    bz = torch.from_numpy(np.load(os.path.join(a.out, "bz_std.npy"))).to(a.device)
    bz = (bz ** 2).mean((1, 2), keepdim=True).sqrt()
    torch.manual_seed(a.seed)
    sampler = lambda f, zb: jvp(f, (zb,), (corr(torch.randn_like(zb)) * bz,))[1]
    with torch.no_grad():
        acc = 0.0
        for q in range(48):
            xb, _, st = d.batch([(d.split["train"][q % len(d.split["train"])], q % d.nm, False, None)])
            acc = acc + sampler(lambda z: dec(z, st), enc(xb, st))[0] ** 2 / 48
        e = 1 if min(ly, lx) > 4 else 0
        acc = acc.reshape(d.nc, ly, DOWN, lx, DOWN)[:, e:ly - e, :, e:lx - e]
        unit = acc.mean((1, 3)).sqrt()

    def variances(t):
        x = members(d, t)
        return var(x), var(x[0::2]), var(x[1::2])

    s, use, t = fit_flow(a, d, variances, clim, hours, hod, unit, bz)

    # map: spread of the withheld members against samples of B, for the most uneven test time
    _, v0, v1 = variances(t)
    maps = {"ensemble": v1.sqrt().cpu()}
    with torch.no_grad():
        xb, _, st = d.batch([(t, 0, False, None)])
        zb, acc = enc(xb, st), 0.0
        for _ in range(48):
            acc = acc + sampler(lambda z: dec(z, st), zb) ** 2 / 48
    for k, v in (("fixed", target_variance(clim, hours, None, None, s)),
                 ("day", target_variance(clim, hours, hod[t], v0, s))):
        maps[k] = (acc.sqrt() * grid_std(v, unit, d))[0].cpu()
    show_spread(a, d, maps, t, *grid_info(a, d))


def fit_flow(a, d, variances, clim, hours, hod, unit, bz, cut=(slice(None), slice(None))):
    """Settings of the error size per channel, their scores, and flow.npz.

    variances(t) -> ensemble variance [c, y, x] of all members, of the even and of the odd ones.
    cut: part of the grid that is scored. Returns the settings, whether the variance of the day helps,
    and the test time with the most uneven spread.
    """
    # by the Gaussian log likelihood of the withheld members
    part = lambda q: q[(slice(None),) + cut]
    thin = lambda q: part(q)[:, ::2, ::2]
    weights, parts = (0.0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9), (0.0, 0.5, 1.0)
    score = lambda v, h: -0.5 * (v.log() + h / v).flatten(1).mean(1).double().cpu()
    nc = clim.shape[1]
    table = torch.zeros(len(parts), len(SMOOTH), len(weights), nc, dtype=torch.float64)
    mean = clim[0].mean((1, 2), keepdim=True)
    floor = 1e-4 * mean
    print("choosing the settings on validation times ...", flush=True)
    wide = [thin(smooth(clim[0], q) if q else clim[0]) for q in WIDEN]
    fixed = torch.zeros(len(WIDEN), len(PATTERN), nc, dtype=torch.float64)
    for t in d.split["val"]:
        v_all, v0, v1 = variances(t)
        h = thin(v_all)
        for a1, q in enumerate(wide):
            for a2, w in enumerate(PATTERN):
                fixed[a1, a2] += score(((1 - w) * mean + w * q).maximum(floor), h)
        for q, h in ((v0, thin(v1)), (v1, thin(v0))):
            sm = [thin(smooth(q, r)) for r in SMOOTH]
            for a1, p in enumerate(parts):
                c = clim[0] if hod[t] not in hours else \
                    (1 - p) * clim[0] + p * clim[1 + hours.index(hod[t])]
                c = thin(c)
                for a2, q in enumerate(sm):
                    for a3, w in enumerate(weights):
                        table[a1, a2, a3] += score(((1 - w) * c + w * q).clamp_min(1e-12).maximum(floor), h)
    best = table.flatten(0, 2).argmax(0)
    s = {"hour": torch.tensor(parts)[best // (len(SMOOTH) * len(weights))],
         "radius": torch.tensor(SMOOTH).float()[best // len(weights) % len(SMOOTH)],
         "day": torch.tensor(weights)[best % len(weights)]}
    best = fixed.flatten(0, 1).argmax(0)
    s["widen"] = torch.tensor(WIDEN).float()[best // len(PATTERN)]
    s["pattern"] = torch.tensor(PATTERN)[best % len(PATTERN)]
    s = {k: v.to(a.device) for k, v in s.items()}
    dx_km, variables = grid_info(a, d)
    print("chosen, mean over the levels of each variable")
    print(f"  {'':42s}{'weight of the day':>18s}{'smoothed over':>15s}{'hour of day':>13s}"
          f"{'static: pattern kept':>22s}")
    for v, i, n in variables:
        m = lambda k: float(s[k][i:i + n].mean())
        print(f"  {v:42s}{m('day'):18.2f}{m('radius') * (dx_km or 1):12.0f} {'km' if dx_km else 'dx'}"
              f"{m('hour'):13.2f}{m('pattern'):22.2f}")

    kinds = ("same everywhere", "climate", "climate of the hour", "ensemble as it is",
             "variance of the day", "static")
    gain = {k: 0.0 for k in kinds}
    act = []
    for t in d.split["test"]:
        v_all, v0, v1 = variances(t)
        act.append(float(part(v_all / mean).mean(0).std()))
        for q, h in ((v0, part(v1)), (v1, part(v0))):
            this = clim[1 + hours.index(hod[t])] if hod[t] in hours else clim[0]
            for k, v in zip(kinds, (mean.expand_as(q), clim[0], this, q,
                                    target_variance(clim, hours, hod[t], q, s),
                                    static_variance(clim[0], s))):
                gain[k] = gain[k] + score(part(v.maximum(floor)), h) / (2 * len(d.split["test"]))
    print("TEST, log likelihood per number of the withheld members, gain over 'same everywhere' "
          "(higher is better)")
    for k in kinds:
        print(f"  {k:24s}{float((gain[k] - gain[kinds[0]]).mean()):+8.3f}")
    rel = lambda k: float((gain[k] - gain[kinds[0]]).mean())
    if rel("static") < 0:
        s["pattern"] = torch.zeros_like(s["pattern"])
        print("static B: no pattern of the error size holds on test times, the same size is used everywhere")
    else:
        print(f"static B: gain {rel('static'):+.3f}, this error size goes into latent_b.ts")
    use = rel(kinds[4]) - max(0.0, rel("static"), rel(kinds[1]), rel(kinds[2])) > 0.002
    print("RESULT: " + ("the variance of the day is better than a static one, use `cycle`" if use else
                        "no real gain from the ensemble of the day, use latent_b.ts for every analysis"))
    np.savez(os.path.join(a.out, "flow.npz"), use=use, unit=unit.cpu().numpy(), bz=bz.cpu().numpy(),
             **{k: v.cpu().numpy() for k, v in s.items()},
             **{"gain_" + k.replace(" ", "_"): v.numpy() for k, v in gain.items()})

    return s, use, d.split["test"][int(np.argmax(act))]


def show_spread(a, d, maps, t, dx_km, variables):
    mean_corr = lambda x, y: float(np.corrcoef(x.numpy().ravel(), y.numpy().ravel())[0, 1])
    block = lambda q: F.avg_pool2d(q[None] ** 2, DOWN)[0].sqrt()
    b = {k: block(q) for k, q in maps.items()}
    print(f"time {t}: pattern correlation of the spread with that of the withheld members")
    print(f"  {'':44s}{'climate':>10s}{'of the day':>12s}")
    for v, i, n in variables:
        for up in ([0] if n == 1 else [0, n // 3, 2 * n // 3]):
            c = i + n - 1 - up
            print(f"  {v if n == 1 else f'{v}, level {up}':44s}"
                  f"{mean_corr(b['fixed'][c], b['ensemble'][c]):10.2f}"
                  f"{mean_corr(b['day'][c], b['ensemble'][c]):12.2f}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    h = dx_km or 1
    title = {"ensemble": "Spread of withheld members", "fixed": "Spread of B, climate",
             "day": "Spread of B, variance of the day"}
    fig, ax = plt.subplots(len(variables), 3, squeeze=False, sharex=True, sharey=True,
                           figsize=(11, 3 * len(variables) + 0.6), constrained_layout=True)
    for row, (v, i, n) in zip(ax, variables):
        c = i + n - 1
        std = float(d.std[c])
        lim = float(np.percentile(maps["ensemble"][c].numpy(), 99)) * std
        for q, k in zip(row, title):
            im = q.imshow(maps[k][c].numpy() * std, origin="lower", cmap="viridis", vmin=0, vmax=lim,
                          extent=[0, d.nx * h, 0, d.ny * h])
        row[0].set_ylabel(v if n == 1 else f"{v}, level 0", fontsize=8)
        fig.colorbar(im, ax=list(row), shrink=0.85)
    for q, k in zip(ax[0], title):
        q.set_title(title[k])
    fig.supxlabel("km" if dx_km else "grid cells")
    fig.savefig(os.path.join(a.out, "flow.png"), dpi=130)
    print(f"wrote {os.path.join(a.out, 'flow.png')}")


def cmd_cycle(a):
    """Model file for one analysis: latent_b.ts with the error size of the day.

    --data holds the background ensemble of this analysis, regridded for one time. Everything
    else comes from --out, where latent_b.ts and flow.npz must exist.
    """
    age = lambda n: os.path.getmtime(os.path.join(a.out, n))
    if not age("corr.npz") < age("flow.npz") < age("latent_b.ts"):
        raise SystemExit("run `corr`, `flow` and `export` in this order first")
    s, use = load_flow(a)
    if not use:
        raise SystemExit("`flow` found no gain: use latent_b.ts for every analysis")
    a.gap = 0
    d = Data(a, one_time=True)
    if not 0 <= a.time < d.nt:
        raise SystemExit(f"--time must be between 0 and {d.nt - 1}")
    clim, hours = variance_climate(a, d)
    day = members(d, a.time).var(0, unbiased=True).cpu()
    v = target_variance(clim, hours, hours_of_day(a.data, d.nt)[a.time], day, s)
    ts = torch.jit.load(os.path.join(a.out, "latent_b.ts"), map_location="cpu")
    buf = dict(ts.named_buffers())["spread"]
    new = grid_std(v, s["unit"], d)
    if buf.shape != new.shape:
        raise SystemExit("latent_b.ts does not fit this grid")
    ratio = (new / buf)[..., d.ny // 8:-(d.ny // 8), d.nx // 8:-(d.nx // 8)]
    with torch.no_grad():
        buf.copy_(new.to(buf.dtype))
    f = a.file or os.path.join(a.data, "latent_b.ts")
    ts.save(f)
    q = np.percentile(ratio.numpy()[:, :, ::4, ::4], [1, 50, 99])
    print(f"{d.nm} members; std relative to the climate: median {q[1]:.2f}, 98% of the points between "
          f"{q[0]:.2f} and {q[2]:.2f}\nwrote {f}")


def show_samples(a, d, show, variables, h, unit):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    title = {"ensemble": "Ensemble perturbation", "none": "B sample, no correlation",
             "channel": "B sample, per channel", "full": "B sample, full"}
    std = d.std[:, 0, 0].numpy()
    fig, ax = plt.subplots(len(variables), len(title), squeeze=False, sharex=True, sharey=True,
                           figsize=(13, 3 * len(variables) + 0.6), constrained_layout=True)
    for row, (v, i0, n) in zip(ax, variables):
        c = i0 + n - 1
        lim = float(np.percentile(np.abs(show["ensemble"][c].numpy() * std[c]), 99.5)) or 1.0
        for q, k in zip(row, title):
            im = q.imshow(show[k][c].numpy() * std[c], origin="lower", cmap="RdBu_r", vmin=-lim,
                          vmax=lim, extent=[0, d.nx * h, 0, d.ny * h])
        row[0].set_ylabel(v if n == 1 else f"{v}, level 0", fontsize=8)
        fig.colorbar(im, ax=list(row), shrink=0.85)
    for q, k in zip(ax[0], title):
        q.set_title(title[k])
    fig.supxlabel(unit)
    fig.savefig(os.path.join(a.out, "corr.png"), dpi=130)
    print(f"wrote {os.path.join(a.out, 'corr.png')}")


class Bundle(nn.Module):
    """Everything the SABER LatentDecoder block needs, in physical units.

    encode: background on the fine grid -> latent state z_b
    decode: latent -> fine grid. Only its Jacobian at z_b is used, so the mean is left out. The
            Jacobian contains Bz^(1/2) and the horizontal correlation: decode sees
            z_b + Bz^(1/2) U (z - z_b), with z_b the detached value of z. The covariance of
            the control variable is then the identity.
    The fine grid is the network grid refined by `average` (see regrid_mpas.py).
    """
    def __init__(self, enc, dec, d, bz, avg, names, levels, taper, corr, spread):
        super().__init__()
        self.enc, self.dec, self.avg, self.corr = enc, dec, avg, corr
        self.register_buffer("s", d.static()[None].clone())
        self.register_buffer("mean", d.mean[None].clone())
        self.register_buffer("std", d.std[None].clone())
        self.register_buffer("bz", bz[None].clone())
        self.register_buffer("spread", spread)              # size of the error, see cmd_flow
        self.register_buffer("taper", taper)                # on the fine grid
        self.register_buffer("shape", torch.tensor(
            [d.nc, d.ny * avg, d.nx * avg, bz.shape[0], bz.shape[1], bz.shape[2]]))
        self.register_buffer("names", torch.tensor(list(",".join(names).encode())))
        self.register_buffer("levels", torch.tensor(levels))

    def encode(self, x):
        if self.avg > 1:
            x = F.avg_pool2d(x, self.avg)
        return self.enc((x - self.mean) / self.std, self.s)

    def decode(self, z):
        zb = z.detach()
        y = self.dec(zb + self.corr(z - zb) * self.bz, self.s) * self.spread * self.std
        if self.avg > 1:
            y = F.interpolate(y, scale_factor=float(self.avg), mode="bilinear",
                              align_corners=False)
        return y * self.taper


class Area:
    """What the exported model needs to know about its grid, for a grid larger than that of the data.
    Terrain and land mask are only read by the network, which the EOF model does not have."""
    def __init__(self, d, ny, nx):
        self.nc, self.ny, self.nx, self.mean, self.std = d.nc, ny, nx, d.mean, d.std
        self.s = torch.zeros(d.s.shape[0], ny, nx)

    def static(self):
        return self.s


def extend(v, ny, nx, width=20):
    """Variance [c, y, x] on a larger grid with the same centre: outside the data it changes from the
    value at the edge to the mean of the area over `width` points."""
    j, i = (ny - v.shape[1]) // 2, (nx - v.shape[2]) // 2
    far = lambda n, p: (p - torch.arange(n)).clamp_min(0) + (torch.arange(n) - (n - 1 - p)).clamp_min(0)
    w = (torch.maximum(far(ny, j)[:, None], far(nx, i)[None]) / width).clamp(max=1.0)
    out = F.pad(v[None], (i, i, j, j), mode="replicate")[0]
    return (1 - w) * out + w * v.mean((1, 2), keepdim=True)


def cmd_export(a):
    """Write latent_b.ts, the one file read by the SABER LatentDecoder block."""
    if not hasattr(torch.jit, "trace_module"):
        raise SystemExit("This PyTorch has no TorchScript export. Run only this step in an "
                         "environment with the version you link SABER to, e.g. torch==2.12.1")
    a.device = "cpu"
    d = Data(a)
    enc, dec = models(a, d)
    gj = os.path.join(a.data, "grid.json")
    if not os.path.exists(gj):
        raise SystemExit("grid.json (written by regrid_mpas.py) is needed for export")
    with open(gj) as fh:
        g = json.load(fh)
    names, avg = g["channels"], g.get("average", 1)
    levels = [g["levels"]] * (len(names) - 1) + [1]
    if sum(levels) != d.nc:
        raise SystemExit("grid.json does not match the number of channels in states.npy")
    bz = torch.from_numpy(np.load(os.path.join(a.out, "bz_std.npy")))
    taper = torch.ones(1, 1, 1, 1)
    if a.taper > 0:
        if "dx" not in g:
            raise SystemExit("--taper needs dx in grid.json")
        taper = edge_taper(d.ny * avg, d.nx * avg, g["dx"] / avg, a.taper * 1000)
        if float(taper.max()) < 1:
            raise SystemExit("--taper is wider than half the grid")
        print(f"B falls to zero over the outer {a.taper:g} km of the grid")
    full = d
    if a.size:
        if not getattr(a, "eof_only", False):
            raise SystemExit("--size is only possible for the EOF model: the network depends on the terrain")
        nx, ny = a.size
        if nx % DOWN or ny % DOWN or nx < d.nx or ny < d.ny:
            raise SystemExit(f"--size: multiples of {DOWN}, at least {d.nx} {d.ny}")
        full = Area(d, ny, nx)
        print(f"grid enlarged from {d.nx} x {d.ny} to {nx} x {ny} points, same centre")
        if a.taper > 0:
            taper = edge_taper(ny * avg, nx * avg, g["dx"] / avg, a.taper * 1000)
    corr, kind = load_correlation(a, full)
    if kind == "missing":
        print("WARNING: no corr.npz, latent points are treated as independent. Run `corr` first")
    else:
        print(f"horizontal correlation: {kind}")
    spread = torch.ones(1, d.nc, full.ny, full.nx)
    if os.path.exists(os.path.join(a.out, "flow.npz")):
        s, use = load_flow(a)
        if os.path.getmtime(os.path.join(a.out, "flow.npz")) < os.path.getmtime(os.path.join(a.out, "corr.npz")):
            raise SystemExit("flow.npz is older than corr.npz: run `flow` again")
        clim, hours = variance_climate(a, d)
        v = static_variance(clim[0], s)
        if a.size:
            v = extend(v, full.ny, full.nx)
        bz = s["bz"].expand(-1, full.ny // DOWN, full.nx // DOWN)
        spread = grid_std(v, s["unit"], full)
        print("size of the error: static" + (", use `cycle` for that of the day" if use else ""))
    elif a.size:
        raise SystemExit("--size needs flow.npz: run `flow` first")
    else:
        print("WARNING: no flow.npz, the size of the error is nearly the same everywhere. Run `flow` first")
    b = Bundle(enc, dec, full, bz, avg, names, levels, taper, corr, spread).eval()
    for p in b.parameters():
        p.requires_grad_(False)
    x = d.state(d.split["test"][0], 0)[None] * d.std + d.mean
    if a.size:
        j, i = (full.ny - d.ny) // 2, (full.nx - d.nx) // 2
        x = F.pad(x, (i, i, j, j), mode="replicate")
    x = x.repeat_interleave(avg, 2).repeat_interleave(avg, 3)
    z = b.encode(x)
    f = a.file or os.path.join(a.out, f"latent_b_{a.size[0]}x{a.size[1]}.ts" if a.size else "latent_b.ts")
    torch.jit.trace_module(b, {"encode": x, "decode": z}).save(f)
    ts = torch.jit.load(f).double()
    b, x = b.double(), x.double()
    z, dz = b.encode(x), torch.randn_like(z, dtype=torch.float64)
    z1 = ts.encode(x).detach().requires_grad_(True)
    y = ts.decode(z1)
    u = torch.zeros_like(y, requires_grad=True)
    got = torch.autograd.grad(torch.autograd.grad(y, z1, u, create_graph=True)[0], u, dz)[0]
    ref = jvp(b.decode, (z,), (dz,))[1]
    if "dx" in g:
        fine, k = g["dx"] / avg, avg * DOWN
        print(f"SABER yaml, interpolation inner geometry: nx {full.nx * avg}, ny {full.ny * avg}, "
              f"dx/dy {fine:g}")
        print(f"SABER yaml, LatentDecoder latent geometry: nx {full.nx // DOWN}, "
              f"ny {full.ny // DOWN}, dx/dy {fine * k:g}")
    print(f"wrote {f}; TorchScript JVP relative error {float((got-ref).norm()/ref.norm()):.1e}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["stats", "train", "bz", "corr", "flow", "check", "export",
                                   "cycle"])
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--gap", type=int, default=6, help="cycles dropped between splits")
    p.add_argument("--latent", type=int, default=64, help="latent channels")
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--crop", type=int, default=128)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--steps", type=int, default=30000, help="0 = EOF model, no training")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--state-weight", type=float, default=0.001)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--local-weight", type=float, default=0.3,
                   help="Bz: 0 = one variance per channel, 1 = fully local")
    p.add_argument("--surface-weight", type=float, default=1.0,
                   help="train: weight of single-level variables (surface pressure) in the EOFs, "
                        "in units of one model level")
    p.add_argument("--overlap", type=int, choices=[1, 3], default=3,
                   help="train: latent points per direction used for one block; 1 = separate blocks")
    p.add_argument("--eof-samples", type=int, default=8000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--taper", type=float, default=0.0,
                   help="export: width in km over which B falls to zero at the grid edge")
    p.add_argument("--corr", choices=["auto", "none", "channel", "full"], default="auto",
                   help="which horizontal correlation to use; auto = the one `corr` found best")
    p.add_argument("--reach", type=int, default=20,
                   help="corr: largest distance of the correlation in latent cells; it is "
                        "damped smoothly, to 0.8 at 0.4 and 0.25 at the full distance")
    p.add_argument("--link", type=int, default=6,
                   help="corr: reach in latent cells of the links between different channels")
    p.add_argument("--time", type=int, default=0, help="cycle: time index in --data")
    p.add_argument("--file", help="cycle, export: output file (default: latent_b.ts in --data or --out)")
    p.add_argument("--size", type=int, nargs=2, metavar=("NX", "NY"),
                   help="export: use the EOF model on a larger grid with the same centre, in network "
                        "grid points; writes latent_b_NXxNY.ts")
    p.add_argument("--case", type=int, nargs=2, metavar=("TIME", "MEMBER"),
                   help="check: indices of the case to map, e.g. a known convective event "
                        "(default: strongest small scales in the test block)")
    p.add_argument("--case-level", type=int, default=0, help="check: level to map, counted from the ground (0 = lowest)")
    a = p.parse_args()
    cfg = os.path.join(a.out, "config.json")
    if a.cmd not in ("stats", "train") and os.path.exists(cfg):
        c = json.load(open(cfg))
        a.width, a.latent = c["width"], c["latent"]
        a.eof_only = c.get("eof_only", False)
        a.surface_weight = c.get("surface_weight", 1.0)
        a.overlap = c.get("overlap", 1)
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
