#!/usr/bin/env python3
"""Latent background error covariance trained directly on the cells of an MPAS mesh.

    B = K K^T,   K = taper * S * D * Bz^(1/2) * U

The latent grid is regular (36 km); the model side is the list of MPAS cells, so nothing is interpolated.
Around every latent point the cells are described by smooth functions of their position, fitted to
the cells that are really there. EOFs of these coefficients give the latent channels; every block of
the decoder uses 3 x 3 latent points. Everything is linear. See docs/theory.rst, "On the mesh".

Run in this order, with --data from prepare_mesh.py:
  train    EOFs, decoder, and the latent state of every member (one pass over all data)
  corr     horizontal correlation, tested against the ensemble
  flow     size of the error; does the ensemble of the day help?
  check    reconstruction on independent times
  export   latent_b.ts for the SABER block LatentDecoder
  cycle    latent_b.ts with the error size of one day
"""
import argparse
import json
import math
import os
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_ae_b as T

SUB = 4                                                  # 9 km boxes per latent point and direction
BINS = 12                                                # positions within a latent cell for the spread


def basis(u, v, p):
    """Orthonormal cosines on the unit square, [..., p * p]."""
    k = torch.arange(p, dtype=u.dtype)
    f = lambda x: torch.cos(math.pi * k * x[..., None]) * torch.where(k > 0, math.sqrt(2.0), 1.0).to(u.dtype)
    return (f(v)[..., :, None] * f(u)[..., None, :]).flatten(-2)


class Mesh:
    """Cells sorted into the blocks of the latent grid, and the fit of the basis functions."""
    def __init__(self, folder, p):
        with np.load(os.path.join(folder, "mesh.npz")) as q:
            m = {k: q[k] for k in q.files}
        self.info, self.p = m, p
        self.lx, self.ly, self.n = int(m["lx"]), int(m["ly"]), len(m["lon"])
        nj = self.lx * self.ly
        order = np.argsort(m["patch"], kind="stable")
        count = np.bincount(m["patch"], minlength=nj)
        self.width = int(count.max())
        slot = np.arange(self.n) - np.repeat(np.cumsum(count) - count, count)
        idx = np.full((nj, self.width), self.n)                                  # n = no cell
        idx[m["patch"][order], slot] = order
        back = np.empty(self.n, dtype="i8")
        back[order] = m["patch"][order] * self.width + slot
        self.idx, self.back = torch.from_numpy(idx), torch.from_numpy(back)
        pos = lambda q: torch.from_numpy(np.append(q, 0.5))[self.idx]
        there = (self.idx < self.n).double()
        phi = basis(pos(m["u"]), pos(m["v"]), p) * there[..., None]              # [block, cell, basis]
        c = there.sum(1).clamp_min(1)[:, None, None]
        gram = phi.transpose(1, 2) @ phi / c + 1e-3 * torch.eye(p * p, dtype=torch.float64)
        fit = torch.linalg.solve(gram, phi.transpose(1, 2) / c)                  # least squares
        self.phi, self.fit = phi.float(), fit.float()                            # fit [block, basis, cell]
        ok = m["valid"]
        good = np.bincount(m["patch"][ok], minlength=nj)
        full = np.median(good[good > 0.5 * good.max()])
        if full < 1.5 * p * p:
            raise SystemExit(f"only {full:.0f} cells per latent point: use --basis {int(math.sqrt(full / 1.5))}")
        self.good = torch.from_numpy((good >= 0.9 * full) & (good == count)).reshape(self.ly, self.lx)
        b = F.pad(self.good[None, None].double(), (1,) * 4)
        self.inner = F.avg_pool2d(b, 3, 1)[0, 0] > 0.999                         # all neighbours good too
        # 9 km boxes: averages of cells for the diagnostics
        self.ny, self.nx = self.ly * SUB, self.lx * SUB
        box = np.bincount(m["box"][ok], minlength=self.ny * self.nx)
        self.box = torch.from_numpy(np.where(ok, m["box"], self.ny * self.nx))
        self.box_n = torch.from_numpy(box).float()
        self.cut = self.window(self.box_n.reshape(self.ny, self.nx) > 0)

    def window(self, ok):
        """Largest centred square of whole latent cells in which every 9 km box has cells."""
        best = None
        for h in range(SUB, min(self.ny, self.nx) // 2 + 1, SUB):
            s = tuple(slice(k // 2 - h, k // 2 + h) for k in (self.ny, self.nx))
            if ok[s].all():
                best = s
        if best is None:
            raise SystemExit("no square area without gaps in the centre of the mesh")
        return best

    def coefficients(self, x):
        """[c, cell] -> [block, basis, c]"""
        x = torch.cat([x, x.new_zeros(len(x), 1)], 1)[:, self.idx]               # [c, block, cell]
        return self.fit @ x.permute(1, 2, 0)

    def cells(self, c):
        """[block, basis, c] -> [c, cell]"""
        return (self.phi @ c).flatten(0, 1)[self.back].T

    def boxes(self, x, cut=True):
        """[c, cell] -> [1, c, y, x], means of 9 km boxes, only the window if cut"""
        s = x.new_zeros(len(x), self.ny * self.nx + 1).index_add_(1, self.box, x)[:, :-1]
        s = (s / self.box_n.clamp_min(1)).reshape(1, len(x), self.ny, self.nx)
        return s[(slice(None), slice(None)) + self.cut] if cut else s

    def bins(self):
        """Position of every cell within its latent cell, one of BINS x BINS."""
        k = lambda q: (torch.from_numpy(q) * BINS).long().clamp(0, BINS - 1)
        return k(self.info["v"]) * BINS + k(self.info["u"])

    def interpolate(self, v):
        """[c, y, x] on the 9 km boxes -> [c, cell], bilinear"""
        g = lambda q, n: torch.from_numpy(q * SUB / n * 2 - 1).to(v.dtype)
        at = torch.stack([g(self.info["gx"], self.nx), g(self.info["gy"], self.ny)], -1)[None, None]
        return F.grid_sample(v[None], at, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0]


class Data:
    def __init__(self, a, one_time=False):
        f = lambda n: os.path.join(a.data, n)
        self.folder = a.data
        self.scale, self.mean = np.load(f("scale.npy")), np.load(f("mean.npy"))
        self.nt, self.nc = self.scale.shape
        with open(f("setup.json")) as fh:
            self.nm = json.load(fh)["members"]
        self.unbias = self.nm / (self.nm - 1)
        self.split = None if one_time else T.splits(self.nt, a.gap)
        self.mesh = Mesh(a.data, a.basis)
        self.ny, self.nx = (s.stop - s.start for s in self.mesh.cut)
        self.err = torch.ones(1, self.nc, 1, 1)            # fields are in units of the mean error
        self.open = (None, None)

    def set_units(self, err):
        self.unit = err                                    # physical size of the mean error
        self.std = torch.from_numpy(err).float()[:, None, None]

    def pert(self, t, m):
        """Member minus ensemble mean in error units, [c, cell]."""
        if self.open[0] != t:
            self.open = (t, np.load(os.path.join(self.folder, f"pert_{t:04d}.npy"), mmap_mode="r"))
        s = torch.from_numpy(self.scale[t] / self.unit).float()[:, None]
        return torch.from_numpy(np.array(self.open[1][m], dtype="f4")) * s

    def variances(self, t):
        """Ensemble variance in 9 km boxes, error units: all, even, odd members. Boxes without cells
        get the area mean, so that smoothing works up to the edge."""
        v = np.load(os.path.join(self.folder, f"var_{t:04d}.npy"))
        v = torch.from_numpy(v) / torch.from_numpy(self.unit ** 2).float()[None, :, None, None]
        hole = (self.mesh.box_n == 0).reshape(self.mesh.ny, self.mesh.nx)
        mean = v[:, :, ~hole].mean(2)
        return [torch.where(hole, k[:, None, None], q) for q, k in zip(v, mean)]


def rows(c):
    return c.flatten(1)                                    # [block, basis, c] -> [block, basis * c]


class Model:
    """E: coefficients -> latent, D: 3 x 3 latent points -> coefficients, both for error units."""
    def __init__(self, mesh, E, D, w):
        self.mesh, self.E, self.D, self.w = mesh, E, D, w  # w: weight of every channel in the EOFs

    def encode(self, x):
        z = rows(self.mesh.coefficients(x) * self.w) @ self.E.T
        return z.T.reshape(1, -1, self.mesh.ly, self.mesh.lx)

    def decode(self, z):
        n = z.shape[1]
        y = F.conv2d(F.pad(z, (1,) * 4, mode="replicate"), self.D.reshape(-1, n, 3, 3))
        y = y[0].flatten(1).T
        return self.mesh.cells(y.reshape(len(y), -1, len(self.w)) / self.w)


def load_model(a, d):
    with np.load(os.path.join(a.out, "model.npz")) as q:
        d.set_units(q["err"])
        return Model(d.mesh, *(torch.from_numpy(q[k]) for k in ("E", "D", "w")))


def newer(a, *names):
    """Stop if a file is older than the one it was made from."""
    age = [os.path.getmtime(os.path.join(a.out, n)) for n in names]
    for i in range(1, len(names)):
        if age[i] < age[i - 1]:
            raise SystemExit(f"{names[i]} is older than {names[i - 1]}: repeat the steps after `train`")


def cmd_train(a):
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "config.json"), "w") as fh:
        json.dump({"basis": a.basis, "latent": a.latent, "data": os.path.abspath(a.data)}, fh)
    d = Data(a)
    tr = d.split["train"]
    print({k: (v[0], v[-1], len(v)) for k, v in d.split.items()}, "(first, last, count)")
    err = np.sqrt((d.scale[tr] ** 2).mean(0))
    d.set_units(err)
    _, variables = T.grid_info(a, d)
    w = torch.ones(d.nc)
    for _, i, n in variables:
        if n == 1:
            w[i] = math.sqrt(a.surface_weight)
    mesh, good = d.mesh, d.mesh.good.flatten()
    size = a.basis ** 2 * d.nc
    print(f"{d.nc} channels x {a.basis ** 2} functions = {size} numbers per block -> {a.latent}; "
          f"{int(good.sum())} of {len(good)} blocks used", flush=True)

    # EOFs of blocks
    rng = np.random.default_rng(1)
    torch.manual_seed(a.seed)
    cases = [(t, m) for t in tr for m in range(d.nm)]
    pick = sorted(cases[k] for k in rng.permutation(len(cases))[:a.fields])      # sorted: fewer files to open
    take = math.ceil(max(4 * a.latent, a.eof_samples) / len(pick))
    X, lost = [], [0.0, 0.0]
    for k, (t, m) in enumerate(pick):
        x = d.pert(t, m) * math.sqrt(d.unbias)
        c = mesh.coefficients(x)
        if k % 20 == 0:                                    # what the basis functions cannot describe
            ok = torch.from_numpy(mesh.info["valid"])
            lost[0] += float(((mesh.cells(c) - x)[:, ok] ** 2).sum())
            lost[1] += float((x[:, ok] ** 2).sum())
        c = rows(c * w)[good]
        X.append(c[torch.randperm(len(c))[:take]].clone())
    print(f"basis functions: {lost[0] / lost[1]:.1%} of the variance is below their resolution of about "
          f"{2 * 36 / a.basis:.0f} km", flush=True)
    X = torch.cat(X)
    if min(X.shape) < a.latent:
        raise SystemExit("--latent is larger than the data supports; reduce it")
    _, sv, V = torch.svd_lowrank(X, q=a.latent, niter=4)
    print(f"{a.latent} EOFs hold {float((sv ** 2).sum() / (X ** 2).sum()):.1%} of the variance", flush=True)
    E = V.T / (sv / math.sqrt(len(X))).clamp_min(1e-6)[:, None]
    del X
    model = Model(mesh, E, None, w)

    # decoder: least squares from 3 x 3 latent points
    zz = zx = 0.0
    inner = mesh.inner.flatten()
    for t, m in sorted(cases[k] for k in np.random.default_rng(2).permutation(len(cases))[:a.fields]):
        x = d.pert(t, m)
        y = rows(mesh.coefficients(x) * w)
        z = (y @ E.T).T.reshape(1, -1, mesh.ly, mesh.lx)
        z = F.unfold(F.pad(z, (1,) * 4, mode="replicate"), 3)[0][:, inner].double()
        zz, zx = zz + z @ z.T, zx + z @ y[inner].double()
    ridge = 1e-4 * zz.diagonal().mean() * torch.eye(len(zz), dtype=zz.dtype)
    model.D = torch.linalg.solve(zz + ridge, zx).T.float()
    print("decoder uses 3x3 latent points", flush=True)

    # latent state of every member; channels become uncorrelated with unit variance
    f = os.path.join(a.out, "latents.npy")
    Z = np.lib.format.open_memmap(f + ".tmp", "w+", "f4", (d.nt, d.nm, a.latent, mesh.ly, mesh.lx))
    for t in range(d.nt):
        for m in range(d.nm):
            Z[t, m] = model.encode(d.pert(t, m))[0].numpy() * math.sqrt(d.unbias)
        if t % 10 == 9 or t == d.nt - 1:
            print(f"latent states {t + 1}/{d.nt}", flush=True)
    keep = mesh.good.numpy()
    second = lambda ts: sum((lambda q: torch.from_numpy(q @ q.T / q.shape[1]))(
        np.moveaxis(Z[t][:, :, keep], 1, 0).reshape(a.latent, -1).astype("f8")) for t in ts) / len(ts)
    cov = second(tr)
    cov = cov + 1e-6 * cov.diagonal().mean() * torch.eye(a.latent, dtype=cov.dtype)
    L = torch.linalg.cholesky(cov)
    Li = torch.linalg.inv(L)
    val = Li @ second(d.split["val"]) @ Li.T
    print(f"val/train latent variance ratio {float(val.diagonal().mean()):.2f} (want about 1)")
    for t in range(d.nt):
        Z[t] = np.einsum("ab,mbyx->mayx", Li.numpy().astype("f4"), Z[t])
    Z.flush()
    del Z
    os.replace(f + ".tmp", f)
    # D works on 3 x 3 points in unfold order: [latent, 9]
    D = torch.einsum("okp,kl->olp", model.D.double().reshape(size, a.latent, 9), L).reshape(size, -1)
    np.savez(os.path.join(a.out, "model.npz"), E=(Li @ E.double()).float().numpy(), D=D.float().numpy(),
             w=w.numpy(), err=err, mean=d.mean[tr].mean(0))
    print(f"wrote {os.path.join(a.out, 'model.npz')}")


def lag_correlation(a, d, size):
    """Mean product of latent states at every distance, over pairs of points inside the mesh."""
    Z = np.load(os.path.join(a.out, "latents.npy"), mmap_mode="r")
    good, c = d.mesh.good.float(), a.latent
    acc = torch.zeros(size * (size // 2 + 1), c, c, dtype=torch.complex64)
    for t in d.split["train"]:
        f = torch.fft.rfft2(torch.from_numpy(np.array(Z[t])) * good, s=(size, size))
        f = f.flatten(2).permute(2, 1, 0)
        for i in range(0, len(f), 256):
            acc[i:i + 256] += f[i:i + 256] @ f[i:i + 256].conj().transpose(1, 2)
    r = torch.stack([torch.fft.irfft2(acc[:, i].T.reshape(c, size, size // 2 + 1), s=(size, size))
                     for i in range(c)])
    one = torch.fft.rfft2(good.double(), s=(size, size))
    count = torch.fft.irfft2(one.abs() ** 2, s=(size, size)).round() * len(d.split["train"]) * d.nm
    return torch.where(count > 0, r / count.clamp_min(1).to(r.dtype), torch.zeros(()))


def cmd_corr(a):
    d = Data(a)
    model = load_model(a, d)
    newer(a, "latents.npy", "model.npz")
    mesh = d.mesh
    reach = min(a.reach, min(mesh.ly, mesh.lx) // 2 - 1)
    size = math.ceil((max(mesh.ly, mesh.lx) + reach + 1) / 8) * 8
    print(f"latent correlation from {len(d.split['train'])} times x {d.nm} members ...", flush=True)
    r = lag_correlation(a, d, size)
    own = r.diagonal().permute(2, 0, 1)
    near = (own[:, 0, 1] + own[:, 1, 0]) / 2 / own[:, 0, 0]
    print(f"neighbour correlation of a channel with itself, 36 km apart: min {near.min():.2f}, "
          f"median {near.median():.2f}, max {near.max():.2f}")
    kernels = {}
    for name, link in (("channel", None), ("full", min(a.link, reach))):
        kernels[name], lost = T.root_kernels(r, reach, link)
        print(f"{name:8s} reach {reach * 36} km, negative part removed {lost:.1%}", flush=True)
        if lost > 0.1:
            print(f"WARNING: the {name} correlation had to be changed a lot, do not trust it")
    del r
    ops = {"none": lambda w: w}
    for name, g in kernels.items():
        ops[name] = T.LatentCorrelation(*g, mesh.ly, mesh.lx)

    def fields():
        torch.manual_seed(a.seed)
        c = math.sqrt(d.unbias)
        for t, m, *_ in T.perturbations(d, "test", 8):
            x = d.pert(t, m)
            out = {"ensemble": mesh.boxes(x) * c, "resolved": mesh.boxes(model.decode(model.encode(x))) * c}
            w = torch.randn(1, a.latent, mesh.ly, mesh.lx)
            for n, op in ops.items():
                out[n] = mesh.boxes(model.decode(op(w)))
            yield out

    dx_km, variables = T.grid_info(a, d)
    print("diagnostics are for means of 9 km boxes in the largest square inside the mesh")
    with torch.no_grad():
        T.compare_samples(a, fields(), kernels, near, d, dx_km, variables)


def correlation(a, d):
    newer(a, "model.npz", "corr.npz")
    with np.load(os.path.join(a.out, "corr.npz")) as q:
        kind = str(q["chosen"]) if a.corr == "auto" else a.corr
        if kind == "none":
            return nn.Identity(), kind
        part = [torch.from_numpy(q[f"{kind}_{n}"]) if q[f"{kind}_{n}"].size else None
                for n in ("short", "long", "mix")]
    return T.LatentCorrelation(*part, d.mesh.ly, d.mesh.lx), kind


def climate(a, d):
    """Mean variance of the training times, [1 + hours, c, y, x], first over all hours."""
    f = os.path.join(a.out, "clim_var.npz")
    if not (os.path.exists(f) and os.path.getmtime(f) > os.path.getmtime(os.path.join(a.out, "model.npz"))):
        hod = T.hours_of_day(a.data, d.nt)
        hours = sorted({hod[t] for t in d.split["train"]})
        acc, n = [0.0 for _ in hours], np.zeros(len(hours))
        for t in d.split["train"]:
            i = hours.index(hod[t])
            acc[i], n[i] = acc[i] + d.variances(t)[0].double(), n[i] + 1
        q = torch.stack([sum(acc) / n.sum()] + [v / k for v, k in zip(acc, n)])
        np.savez(f, var=torch.stack([T.smooth(v.float(), 2) for v in q]).numpy(), hours=np.array(hours))
    with np.load(f) as q:
        return torch.from_numpy(q["var"]), [int(h) for h in q["hours"]]


def cmd_flow(a):
    d = Data(a)
    model = load_model(a, d)
    mesh = d.mesh
    corr = correlation(a, d)[0]
    clim, hours = climate(a, d)
    hod = T.hours_of_day(a.data, d.nt)
    # spread of the latent part by itself; it depends only on the position in the latent cell
    torch.manual_seed(a.seed)
    use = mesh.inner.flatten()[torch.from_numpy(mesh.info["patch"])]
    at, acc, n = mesh.bins()[use], torch.zeros(d.nc, BINS ** 2, dtype=torch.float64), 0
    with torch.no_grad():
        for _ in range(48):
            y = model.decode(corr(torch.randn(1, a.latent, mesh.ly, mesh.lx)))[:, use]
            acc.index_add_(1, at, y.double() ** 2)
            n = n + torch.bincount(at, minlength=BINS ** 2)
    if (n == 0).any():
        raise SystemExit("too few cells to find the spread within a latent cell")
    unit = (acc / n).sqrt().float()
    s, _, t = T.fit_flow(a, d, d.variances, clim, hours, hod, unit, torch.ones(a.latent, 1, 1), mesh.cut)

    # map: spread of the withheld members against samples of B, for the most uneven test time
    _, v0, v1 = d.variances(t)
    cut = lambda q: q[(slice(None),) + mesh.cut]
    maps = {"ensemble": cut(v1).sqrt()}
    for k, v in (("fixed", T.target_variance(clim, hours, None, None, s)),
                 ("day", T.target_variance(clim, hours, hod[t], v0, s))):
        S, acc = size_at_cells(d, v, unit), 0.0
        with torch.no_grad():
            for _ in range(48):
                y = model.decode(corr(torch.randn(1, a.latent, mesh.ly, mesh.lx))) * S
                acc = acc + mesh.boxes(y ** 2)[0] / 48
        maps[k] = acc.sqrt()
    T.show_spread(a, d, maps, t, *T.grid_info(a, d))


def size_at_cells(d, v, unit):
    """S [c, cell]: wanted standard deviation divided by the spread that the latent part has itself."""
    return d.mesh.interpolate(v.float()).clamp_min(0).sqrt() / unit[:, d.mesh.bins()]


def cmd_check(a):
    d = Data(a)
    model = load_model(a, d)
    mesh = d.mesh
    dx_km, variables = T.grid_info(a, d)
    cut = mesh.cut
    if a.window:
        nx, ny = a.window
        cut = tuple(slice(k // 2 - n // 2, k // 2 + n // 2) for k, n in ((mesh.ny, ny), (mesh.nx, nx)))
        if nx % 2 or ny % 2 or not (mesh.box_n.reshape(mesh.ny, mesh.nx)[cut] > 0).all():
            raise SystemExit("--window NX NY: even numbers, inside the mesh")
    mesh.cut = cut
    ok = mesh.inner.flatten()[torch.from_numpy(mesh.info["patch"])]             # away from the edge
    bands = T.Bands(cut[0].stop - cut[0].start, cut[1].stop - cut[1].start, "cpu")
    acc = {k: 0.0 for k in ("cell", "cell_all", "box", "box_all")}
    pw = {k: 0.0 for k in ("truth", "ae", "err")}
    strong, case = np.zeros(2), (-1.0, None)
    good = mesh.good.flatten()
    for t, m, *_ in T.perturbations(d, "test", 8):
        x = d.pert(t, m)
        y = model.decode(model.encode(x))
        acc["cell"] += ((y - x)[:, ok] ** 2).mean(1).double()
        acc["cell_all"] += (x[:, ok] ** 2).mean(1).double()
        bx, by = mesh.boxes(x), mesh.boxes(y)
        acc["box"] += ((by - bx) ** 2).mean((0, 2, 3)).double()
        acc["box_all"] += (bx ** 2).mean((0, 2, 3)).double()
        for k, v in zip(pw, (bx, by, by - bx)):
            pw[k] = pw[k] + bands(v).double().numpy().sum(0)
        block = lambda q: q.new_zeros(len(good)).index_add_(
            0, torch.from_numpy(mesh.info["patch"]), (q ** 2).mean(0))[good]
        e, r = block(x), block(y - x)
        top = e.topk(max(1, len(e) // 100)).indices
        strong += [float(r[top].sum()), float(e[top].sum())]
        small = float((bx - F.avg_pool2d(bx, 9, 1, 4, count_include_pad=False)).pow(2).mean())
        if small > case[0]:
            case = (small, (t, m))
    ratio = lambda k, sl=slice(None): math.sqrt(float(acc[k][sl].sum() / acc[k + "_all"][sl].sum()))
    print("TEST increment error ratio (rms, 0 = perfect, 1 = no skill)")
    print(f"  {'':42s}{'MPAS cells':>12s}{'9 km means':>12s}")
    for v, sl in [("all channels", slice(None))] + [(v, slice(i, i + n)) for v, i, n in variables]:
        print(f"  {v:42s}{ratio('cell', sl):12.3f}{ratio('box', sl):12.3f}")
    print(f"  {'strongest 1% of latent cells':42s}{math.sqrt(strong[0] / strong[1]):12.3f}")
    print(f"By wavelength, 9 km means in a window of {cut[1].stop - cut[1].start} x {cut[0].stop - cut[0].start}")
    print(f"  {'wavelength [km]':>18s}{'share':>9s}{'error ratio':>13s}{'amplitude kept':>16s}")
    for b in range(bands.n):
        hi = f"{bands.edges[b + 1] * dx_km:g}" if b < bands.n - 1 else "domain"
        q = pw["truth"][b]
        print(f"  {f'{bands.edges[b] * dx_km:g} - ' + hi:>18s}{q / pw['truth'].sum():9.1%}"
              f"{math.sqrt(pw['err'][b] / q):13.2f}{math.sqrt(pw['ae'][b] / q):16.2f}")
    if a.case and not (0 <= a.case[0] < d.nt and 0 <= a.case[1] < d.nm):
        raise SystemExit("--case TIME MEMBER: index out of range")
    t, m = a.case or case[1]
    if t not in d.split["test"]:
        print(f"WARNING: time {t} is outside the test block")
    x = d.pert(t, m)
    y = model.decode(model.encode(x))
    np.savez(os.path.join(a.out, "check.npz"), **{k: v.numpy() for k, v in acc.items()},
             **{f"power_{k}": v for k, v in pw.items()}, band_edges=np.array(bands.edges) * dx_km)
    print(f"CASE time {t}, member {m} minus ensemble mean")
    show_case(a, d, x, y, variables)


def show_case(a, d, x, y, variables):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    m = d.mesh.info
    use = [v for v in variables if v[2] == 1 or a.case_level < v[2]]
    fig, ax = plt.subplots(len(use), 3, figsize=(12, 3.7 * len(use)), squeeze=False, sharex=True, sharey=True,
                           constrained_layout=True)
    km, dot = 36.0, 3e5 / d.mesh.n
    for row, (v, i, n) in zip(ax, use):
        c = i if n == 1 else i + n - 1 - a.case_level
        f = [q[c].numpy() * d.unit[c] for q in (x, y, y - x)]
        lim = float(np.percentile(np.abs(f[0]), 99.5)) or 1.0
        for q, g, title in zip(row, f, ("Member - mean", "Encoder and decoder", "Error")):
            im = q.scatter(m["gx"] * km, m["gy"] * km, c=g, s=dot, marker="s", lw=0, cmap="RdBu_r", vmin=-lim,
                           vmax=lim, rasterized=True)
            q.set_aspect("equal")
            if row is ax[0]:
                q.set_title(title)
        row[0].set_ylabel(v if n == 1 else f"{v}, level {a.case_level}", fontsize=8)
        fig.colorbar(im, ax=list(row), shrink=0.8)
    fig.supxlabel("km")
    fig.savefig(os.path.join(a.out, "case.png"), dpi=150)
    print(f"  wrote {os.path.join(a.out, 'case.png')}")


class Bundle(nn.Module):
    """What the SABER block LatentDecoder reads. Model side: [1, channel, 1, cell], cells in the order of
    the mesh file. Index lists are stored as real numbers because the precision of the whole model may be
    changed after reading."""
    def __init__(self, d, model, corr, spread, taper, mean, names, levels):
        super().__init__()
        mesh, self.corr = d.mesh, corr
        self.nb, self.nc, self.nk = mesh.p ** 2, d.nc, model.E.shape[0]
        self.nj, self.width, self.ly, self.lx = mesh.ly * mesh.lx, mesh.width, mesh.ly, mesh.lx
        for k, v in dict(idx=mesh.idx, back=mesh.back).items():
            self.register_buffer(k, v.double())
        self.register_buffer("phi", mesh.phi)
        self.register_buffer("fit", mesh.fit)
        self.register_buffer("w", model.w)
        self.register_buffer("E", model.E)
        self.register_buffer("D", model.D.reshape(-1, self.nk, 3, 3))
        self.register_buffer("unit", d.std[:, 0].clone())
        self.register_buffer("mean", torch.from_numpy(mean).float()[:, None])
        self.register_buffer("spread", spread)
        self.register_buffer("taper", taper.float()[None])
        self.register_buffer("lonlat", torch.from_numpy(np.stack([mesh.info["lon"], mesh.info["lat"]])))
        self.register_buffer("shape", torch.tensor([d.nc, 1, mesh.n, self.nk, mesh.ly, mesh.lx]))
        self.register_buffer("names", torch.tensor(list(",".join(names).encode())))
        self.register_buffer("levels", torch.tensor(levels))

    def encode(self, x):
        x = (x[0, :, 0] - self.mean) / self.unit
        x = torch.cat([x, x[:, :1] * 0], 1)
        x = x.index_select(1, self.idx.long().flatten()).reshape(self.nc, self.nj, self.width)
        c = (self.fit @ x.permute(1, 2, 0)) * self.w
        return (c.reshape(self.nj, -1) @ self.E.t()).t().reshape(1, self.nk, self.ly, self.lx)

    def decode(self, z):
        zb = z.detach()
        z = zb + self.corr(z - zb)
        y = F.conv2d(F.pad(z, (1, 1, 1, 1), mode="replicate"), self.D)
        y = self.phi @ (y[0].flatten(1).t().reshape(self.nj, self.nb, self.nc) / self.w)
        y = y.reshape(-1, self.nc).index_select(0, self.back.long()).t()
        return (y * self.unit * self.spread * self.taper)[None, :, None]


def cmd_export(a):
    if not hasattr(torch.jit, "trace_module"):
        raise SystemExit("This PyTorch has no TorchScript export. Use the version you link SABER to, "
                         "e.g. torch==2.12.1")
    d = Data(a)
    model = load_model(a, d)
    newer(a, "model.npz", "corr.npz", "flow.npz")
    corr, kind = correlation(a, d)
    s, use = T.load_flow(a)
    clim, _ = climate(a, d)
    spread = size_at_cells(d, T.static_variance(clim[0], s), s["unit"])
    edge = torch.from_numpy(d.mesh.info["edge"]) / 1000
    taper = 0.5 * (1 - torch.cos(math.pi * (edge / a.taper).clamp(max=1))) if a.taper > 0 else edge * 0 + 1
    with open(os.path.join(a.data, "grid.json")) as fh:
        g = json.load(fh)
    levels = [g["levels"]] * (len(g["channels"]) - 1) + [1]
    with np.load(os.path.join(a.out, "model.npz")) as q:
        mean = q["mean"]
    b = Bundle(d, model, corr, spread, taper, mean, g["channels"], levels).eval()
    print(f"horizontal correlation: {kind}; size of the error: static"
          + (", use `cycle` for that of the day" if use else ""))
    print(f"B falls to zero over the outer {a.taper:g} km of the mesh")
    x = b.mean[None, :, None] + d.pert(d.split["test"][0], 0)[None, :, None] * b.unit[:, None]
    z = b.encode(x)
    f = a.file or os.path.join(a.out, "latent_b.ts")
    torch.jit.trace_module(b, {"encode": x, "decode": z}).save(f)
    ts = torch.jit.load(f)
    z1 = ts.encode(x).detach().requires_grad_(True)
    y = ts.decode(z1)
    u, dz = torch.zeros_like(y, requires_grad=True), torch.randn_like(z)
    got = torch.autograd.grad(torch.autograd.grad(y, z1, u, create_graph=True)[0], u, dz)[0]
    ref = T.jvp(b.decode, (z,), (dz,))[1]
    print(f"SABER yaml, LatentDecoder latent geometry: nx {d.mesh.lx}, ny {d.mesh.ly}, dx/dy 36000, "
          f"centre [{g['lon0']:.6f}, {g['lat0']:.6f}]")
    print(f"wrote {f} for {d.mesh.n} cells; difference to the model {float((got - ref).norm() / ref.norm()):.1e}")


def cmd_cycle(a):
    """Model file for one analysis. --data: its background ensemble from prepare_mesh.py."""
    newer(a, "corr.npz", "flow.npz", "latent_b.ts")
    s, use = T.load_flow(a)
    if not use:
        raise SystemExit("`flow` found no gain: use latent_b.ts for every analysis")
    with open(os.path.join(a.out, "config.json")) as fh:
        train = json.load(fh)["data"]
    d = Data(a, one_time=True)
    load_model(a, d)
    with np.load(os.path.join(train, "mesh.npz")) as q:
        if len(q["lon"]) != d.mesh.n or not np.allclose(q["gx"], d.mesh.info["gx"]):
            raise SystemExit("--data is not on the mesh and latent grid of the training")
    with np.load(os.path.join(a.out, "clim_var.npz")) as q:
        clim, hours = torch.from_numpy(q["var"]), [int(h) for h in q["hours"]]
    v = T.target_variance(clim, hours, T.hours_of_day(a.data, d.nt)[a.time], d.variances(a.time)[0], s)
    ts = torch.jit.load(os.path.join(a.out, "latent_b.ts"), map_location="cpu")
    buf = dict(ts.named_buffers())["spread"]
    new = size_at_cells(d, v, s["unit"])
    q = np.percentile((new / buf)[:, d.mesh.info["valid"]].numpy()[:, ::7], [1, 50, 99])
    with torch.no_grad():
        buf.copy_(new)
    f = a.file or os.path.join(a.data, "latent_b.ts")
    ts.save(f)
    print(f"{d.nm} members; std relative to the static one: median {q[1]:.2f}, 98% of the points between "
          f"{q[0]:.2f} and {q[2]:.2f}\nwrote {f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["train", "corr", "flow", "check", "export", "cycle"])
    p.add_argument("--data", required=True, help="folder written by prepare_mesh.py")
    p.add_argument("--out", required=True)
    p.add_argument("--latent", type=int, default=256, help="train: latent channels")
    p.add_argument("--basis", type=int, default=6,
                   help="train: functions per direction in a latent cell; 6 resolves about 12 km, 4 about 18 km")
    p.add_argument("--surface-weight", type=float, default=10.0, help="train: weight of surface pressure in the EOFs")
    p.add_argument("--eof-samples", type=int, default=40000, help="train: blocks for the EOFs")
    p.add_argument("--fields", type=int, default=400, help="train: perturbations read for the EOFs and the decoder")
    p.add_argument("--gap", type=int, default=6, help="cycles dropped between splits")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reach", type=int, default=20, help="corr: largest distance of the correlation, latent cells")
    p.add_argument("--link", type=int, default=6, help="corr: largest distance of links between channels, latent cells")
    p.add_argument("--corr", choices=["auto", "none", "channel", "full"], default="auto")
    p.add_argument("--window", type=int, nargs=2, metavar=("NX", "NY"),
                   help="check: window for the 9 km scores, to compare with a model of the same window")
    p.add_argument("--case", type=int, nargs=2, metavar=("TIME", "MEMBER"), help="check: case to map")
    p.add_argument("--case-level", type=int, default=0, help="check: level to map, 0 = lowest")
    p.add_argument("--taper", type=float, default=100.0,
                   help="export: km over which B falls to zero at the edge of the mesh")
    p.add_argument("--time", type=int, default=0, help="cycle: time index in --data")
    p.add_argument("--file", help="export, cycle: output file")
    a = p.parse_args()
    a.device = "cpu"
    if a.cmd != "train":
        with open(os.path.join(a.out, "config.json")) as fh:
            c = json.load(fh)
        a.basis, a.latent = c["basis"], c["latent"]
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
