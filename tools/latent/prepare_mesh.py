#!/usr/bin/env python3
"""Ensemble of 6-h forecasts -> training data on the cells of the MPAS mesh. Nothing is interpolated.

For every cycle the model variables are converted to analysis variables, and the perturbations from
the ensemble mean are written for every cell. Output in --out:

  pert_0000.npy ...  [member, channel, cell], 16 bit, (member - mean) / scale of this time and channel
  var_0000.npy ...   [3, channel, y, x], ensemble variance averaged over 9 km boxes: all, even, odd members
  scale.npy          [time, channel], spread, physical units
  mean.npy           [time, channel], area mean
  mesh.npz           cells, their position in the latent grid, distance to the edge of the mesh
  grid.json, times.txt

  python prepare_mesh.py --mesh mesh.nc --pattern "ens/{time:%Y%m%d%H}/m_{member:02d}/out.{valid:%H}.nc" \\
      --start 2026-01-01T00 --end 2026-01-30T18 --members 32 --out mesh_data --workers 16
"""
import argparse
import glob
import json
import mmap
import multiprocessing
import os
import time
from datetime import datetime, timedelta

import netCDF4
import numpy as np
from scipy.spatial import ConvexHull

from regrid_mpas import R, analysis_tq, cores, free_cores, merc, read

LATENT, BOX = 36000.0, 9000.0           # latent spacing, boxes for variances and diagnostics [m]
SUB = int(LATENT / BOX)


def shared(shape, dtype):
    """Array in memory that forked workers can write to."""
    n = int(np.prod(shape)) * np.dtype(dtype).itemsize
    return np.frombuffer(mmap.mmap(-1, n), dtype).reshape(shape)


def edge_distance(x, y):
    """Distance [m] of every cell to the outline of the mesh, which must be convex."""
    p = np.column_stack([x, y])
    d = np.full(len(x), np.inf)
    for a, b, c in ConvexHull(p).equations:
        d = np.minimum(d, -(p @ np.array([a, b]) + c))
    return np.maximum(d, 0.0)


def mesh_info(f, margin, lon0=None, lat0=None):
    """Position of every cell in the regular latent grid (Mercator, 36 km)."""
    with netCDF4.Dataset(f) as d:
        lon, lat = (np.degrees(np.asarray(d[n][:], dtype="f8")) for n in ("lonCell", "latCell"))
        if "indexToCellID" in d.variables:
            i = np.asarray(d["indexToCellID"][:])
            if not np.array_equal(i, np.arange(1, len(i) + 1)):
                raise SystemExit("the cells of the mesh file are not in the order of indexToCellID")
        bdy = np.asarray(d["bdyMaskCell"][:]) if "bdyMaskCell" in d.variables else np.zeros(len(lon))
    if lon0 is None or lat0 is None:
        ref = np.degrees(np.angle(np.exp(1j * np.radians(lon)).mean()))
        x, y = merc(lon, lat, ref)
        lon0 = ref + np.degrees((x.min() + x.max()) / 2 / R)
        lat0 = np.degrees(np.arcsin(np.tanh((y.min() + y.max()) / 2 / R)))
    lon0 = (lon0 + 180) % 360 - 180
    x, y = merc(lon, lat, lon0)
    y = y - merc(lon0, lat0, lon0)[1]
    lx, ly = (2 * int(np.ceil(np.abs(q).max() / LATENT + 1e-6)) for q in (x, y))
    gx, gy = x / LATENT + lx / 2, y / LATENT + ly / 2
    i, j = np.floor(gx).astype(int), np.floor(gy).astype(int)
    edge = edge_distance(x, y)
    valid = (edge >= margin * 1000) & (bdy == 0)
    bx, by = np.floor(gx * SUB).astype(int), np.floor(gy * SUB).astype(int)
    return dict(lon=lon, lat=lat, lon0=lon0, lat0=lat0, lx=lx, ly=ly, patch=j * lx + i,
                u=gx - i, v=gy - j, gx=gx, gy=gy, edge=edge, valid=valid, box=by * lx * SUB + bx)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for n in ("mesh", "pattern", "start", "end", "out"):
        p.add_argument("--" + n, required=True)
    p.add_argument("--members", type=int, required=True)
    p.add_argument("--first-member", type=int, default=1)
    p.add_argument("--every", type=int, default=6, help="hours between cycles")
    p.add_argument("--lead", type=int, default=6, help="forecast length in hours")
    p.add_argument("--lon0", type=float, help="centre of the latent grid (default: centre of the mesh)")
    p.add_argument("--lat0", type=float)
    p.add_argument("--margin", type=float, default=20.0,
                   help="km from the edge of the mesh that are not used for statistics; cells with "
                        "bdyMaskCell > 0 are never used")
    p.add_argument("--skip-missing", action="store_true",
                   help="leave out cycles with missing or truncated files instead of stopping")
    p.add_argument("--workers", type=int, default=1, help="files read at the same time")
    a = p.parse_args()

    m = mesh_info(a.mesh, a.margin, a.lon0, a.lat0)
    n, ok = len(m["lon"]), m["valid"]
    print(f"{n} cells, {ok.mean():.1%} used for statistics; latent grid {m['lx']} x {m['ly']} of 36 km, "
          f"centre {m['lon0']:.4f} {m['lat0']:.4f}")
    size = np.median(np.unique(m["patch"][ok], return_counts=True)[1])
    print(f"cells per latent point: {size:.0f}")

    t0, t1 = datetime.fromisoformat(a.start), datetime.fromisoformat(a.end)
    times = [t0 + timedelta(hours=h) for h in range(0, int((t1 - t0).total_seconds() // 3600) + 1, a.every)]
    files = [[a.pattern.format(time=T, valid=T + timedelta(hours=a.lead), member=k + a.first_member)
              for k in range(a.members)] for T in times]
    b = np.array([[os.path.getsize(f) if os.path.exists(f) else 0 for f in row] for row in files])
    if not b.any():
        raise SystemExit(f"No files found. First name tried: {files[0][0]}")
    bad = b < 0.5 * np.median(b[b > 0])
    if bad.any():
        print(f"{int((b == 0).sum())} files missing, {int((bad & (b > 0)).sum())} too small:")
        for T, row, q in zip(times, files, bad):
            if q.any():
                print(f"  cycle {T:%Y-%m-%d %H}: {q.sum()} of {a.members}, first {row[int(q.argmax())]}")
        if not a.skip_missing:
            raise SystemExit("Stopped. Use --skip-missing to leave out these cycles")
        times, files = ([v for v, q in zip(w, bad.any(1)) if not q] for w in (times, files))
        if not times:
            raise SystemExit("No complete cycle is left")

    with netCDF4.Dataset(files[0][0]) as d:
        nz = d.dimensions["nVertLevels"].size if "nVertLevels" in d.dimensions else \
            d["uReconstructZonal"].shape[-1]
    nc, nm = 4 * nz + 1, a.members
    print(f"{len(times)} complete cycles; {len(times) * nm * nc * n * 2 / 1e9:.0f} GB")
    os.makedirs(a.out, exist_ok=True)
    out = lambda name: os.path.join(a.out, name)
    setup = {"times": [f"{T:%Y-%m-%dT%H}" for T in times], "members": nm, "channels": nc, "cells": n,
             "args": {k: v for k, v in vars(a).items() if k not in ("out", "skip_missing", "workers")}}
    if os.path.exists(out("setup.json")):
        with open(out("setup.json")) as fh:
            same = json.load(fh) == json.loads(json.dumps(setup))
        if not same:
            raise SystemExit(f"{a.out} holds data of other settings: delete it or choose another --out")
    else:
        for f in glob.glob(out("pert_*.npy")) + glob.glob(out("var_*.npy")) + glob.glob(out("sum_*.npz")):
            os.remove(f)
        with open(out("setup.json"), "w") as fh:
            json.dump(setup, fh)
    np.savez(out("mesh.npz"), **m)
    with open(out("times.txt"), "w") as fh:
        fh.writelines(f"{i} {T:%Y-%m-%d_%H} + {a.lead} h\n" for i, T in enumerate(times))
    with open(out("grid.json"), "w") as fh:
        json.dump({"dx": BOX, "nx": m["lx"] * SUB, "ny": m["ly"] * SUB, "lon0": m["lon0"], "lat0": m["lat0"],
                   "levels": nz, "level_order": "top first",
                   "channels": ["air_temperature", "water_vapor_mixing_ratio_wrt_moist_air",
                                "eastward_wind", "northward_wind", "air_pressure_at_surface"]}, fh, indent=1)

    raw, half = shared((nm, nc, n), "f4"), shared((nm, nc, n), "f2")
    mean, scale = shared((nc,), "f8"), shared((nc,), "f8")
    nbox = m["lx"] * m["ly"] * SUB ** 2
    var = shared((3, nc, nbox), "f4")
    count = np.maximum(np.bincount(m["box"][ok], minlength=nbox), 1)
    every = np.arange(n)
    global load, convert

    def load(job):
        k, f = job
        t = time.time()
        with netCDF4.Dataset(f) as d:
            if d.dimensions["nCells"].size != n:
                raise ValueError(f"{f} is not on the mesh")
            g = lambda v: read(d, v, every)
            T, q = analysis_tq(g, d.variables)
            for i, c in enumerate((T, q, g("uReconstructZonal"), g("uReconstructMeridional"))):
                raw[k, i * nz:(i + 1) * nz] = c[:, ::-1].T                      # top first
            raw[k, -1] = g("surface_pressure")
        if not np.isfinite(raw[k]).all():
            raise ValueError(f"non-finite values from {f}")
        return time.time() - t

    def convert(c):
        x = raw[:, c].astype("f8")
        mu = x.mean(0)
        x -= mu
        mean[c] = mu[ok].mean()
        scale[c] = np.sqrt((x[:, ok] ** 2).sum(0).mean() / (nm - 1))
        if scale[c] == 0:
            raise ValueError(f"channel {c}: all members are equal")
        half[:, c] = x / scale[c]
        for i, s in enumerate((slice(None), slice(0, None, 2), slice(1, None, 2))):
            var[i, c] = np.bincount(m["box"][ok], x[s][:, ok].var(0, ddof=1), nbox) / count

    free_cores()
    print(f"{a.workers} workers on {cores()} cores", flush=True)
    pool = multiprocessing.get_context("fork").Pool(a.workers, free_cores) if a.workers > 1 else None
    for it, row in enumerate(files):
        if os.path.exists(out(f"sum_{it:04d}.npz")):
            continue
        t = time.time()
        sec = pool.map(call_load, enumerate(row), 1) if pool else [load(j) for j in enumerate(row)]
        t_read = time.time() - t
        pool.map(call_convert, range(nc)) if pool else [convert(c) for c in range(nc)]
        for name, x in ((f"pert_{it:04d}.npy", half),
                        (f"var_{it:04d}.npy", var.reshape(3, nc, m["ly"] * SUB, m["lx"] * SUB))):
            with open(out(name + ".tmp"), "wb") as fh:
                np.lib.format.write_array_header_1_0(fh, np.lib.format.header_data_from_array_1_0(x))
                fh.write(memoryview(np.ascontiguousarray(x)).cast("B"))
            os.replace(out(name + ".tmp"), out(name))
        np.savez(out("tmp.npz"), mean=mean, scale=scale)
        os.replace(out("tmp.npz"), out(f"sum_{it:04d}.npz"))                     # marks the cycle as finished
        print(f"{times[it]:%Y-%m-%d %H} done ({it + 1}/{len(times)})  {time.time() - t:.0f} s; "
              f"reading {t_read:.0f} s, {np.mean(sec):.1f} s per file", flush=True)
    if pool:
        pool.close()
    q = [np.load(out(f"sum_{it:04d}.npz")) for it in range(len(times))]
    for name in ("mean", "scale"):
        np.save(out(name + ".npy"), np.stack([v[name] for v in q]))
    print(f"wrote {a.out}")


def call_load(job):
    return load(job)            # set in main() before the workers start


def call_convert(c):
    return convert(c)


if __name__ == "__main__":
    main()
