#!/usr/bin/env python3
"""Regrid an MPAS ensemble (any mesh shape) to the regular training grid.

    big source mesh (ensemble)  --->  regular Mercator network grid
                                      with the TARGET mesh's terrain and levels

The target (e.g. 3 km rectangular) mesh only supplies terrain, land mask and level
heights. Data go straight from the source mesh to the network grid, so they are
interpolated once, not twice. Without --tgt-mesh, the source mesh supplies its own terrain and
levels: use this when the analysis mesh does not exist yet.

Writes states.npy, static.npy, grid.json and times.txt (one line per time index) for
train_ae_b.py. A stopped run continues when the same command is given again.
Channels: T, q (specific humidity), u, v on all levels (TOP LEVEL FIRST, the order
MPAS-JEDI uses in its Atlas fields), then surface pressure.

Example
  python regrid_mpas.py --src-mesh circle.init.nc --tgt-mesh rect.init.nc \
    --pattern "/ens/{time:%Y%m%d%H}/mem{member:03d}/mpasout.{valid:%Y-%m-%d_%H.%M.%S}.nc" \
    --start 2026-01-01T00 --end 2026-01-31T18 --members 32 --lead 6 \
    --lon0 LON --lat0 LAT --nx 512 --ny 512 --dx 3000 --out DIR
{time} is the forecast start, {valid} = time + lead.

Use 6-h FORECASTS. Model variables are converted to analysis variables on the source mesh,
before interpolation. Fields needed:
  T   temperature, or theta with pressure (or pressure_p + pressure_base)
  q   spechum, or qv
  u, v, ps   uReconstructZonal, uReconstructMeridional, surface_pressure
Mesh files need: latCell, lonCell, zgrid; the target mesh also needs ter, landmask.
"""
import argparse
import json
import multiprocessing
import os
import time
from datetime import datetime, timedelta

import netCDF4
import numpy as np
from numpy.lib.format import open_memmap
from scipy.sparse import csr_matrix
from scipy.spatial import Delaunay, cKDTree

R = 6371229.0            # Earth radius in both MPAS and Atlas
G, RD, CP, P0 = 9.80616, 287.0, 1004.5, 1.0e5
LAPSE = 0.0065


def merc(lon, lat, lon0):
    """Degrees -> Mercator metres, true scale at the equator (the Atlas default)."""
    lon, lat = np.asarray(lon), np.asarray(lat)
    dl = (lon - lon0 + 180.0) % 360.0 - 180.0
    return R * np.radians(dl), R * np.arctanh(np.sin(np.radians(lat)))


class Interp:
    """Linear interpolation on the triangulated cell centres; nearest outside."""
    def __init__(self, xs, ys, xt, yt):
        src = np.column_stack([np.asarray(xs), np.asarray(ys)])
        tgt = np.column_stack([xt, yt])
        # keep only source cells near the target: the source may be far bigger
        pad = 0.1 * np.ptp(tgt, axis=0).max() + 1.0e5
        near = ((src > tgt.min(0) - pad) & (src < tgt.max(0) + pad)).all(1)
        self.keep = np.where(near)[0]
        if len(self.keep) < 3:
            raise SystemExit("The meshes do not overlap: check --lon0/--lat0")
        src = src[self.keep]
        tri = Delaunay(src)
        f = tri.find_simplex(tgt)
        T = tri.transform[f]
        b = np.einsum("nij,nj->ni", T[:, :2], tgt - T[:, 2])
        self.w = np.column_stack([b, 1 - b.sum(1)])
        self.i = tri.simplices[f]
        dist, nn = cKDTree(src).query(tgt)
        self.outside = f < 0
        self.i[self.outside] = nn[self.outside, None]
        self.w[self.outside] = [1.0, 0.0, 0.0]
        self.far = float(dist[self.outside].max()) if self.outside.any() else 0.0
        n = len(tgt)
        self.op = csr_matrix((self.w.ravel(), self.i.ravel(), np.arange(0, 3 * n + 1, 3)),
                             shape=(n, len(src)))

    def __call__(self, a):
        """[cell, ...] (already subset with .keep) -> [point, ...]"""
        return self.op @ a


def read(nc, name, keep):
    v = np.ma.filled(nc.variables[name][:], np.nan)
    if nc.variables[name].dimensions[0] == "Time":
        v = v[0]
    return v[keep].astype("f8")


def analysis_tq(get, names):
    """Temperature [K] and specific humidity [kg/kg], from the file or from model variables."""
    if "temperature" in names:
        T = get("temperature")
    else:
        p = get("pressure") if "pressure" in names else get("pressure_p") + get("pressure_base")
        T = get("theta") * (p / P0) ** (RD / CP)
    if "spechum" in names:
        return T, get("spechum")
    qv = get("qv")
    return T, qv / (1 + qv)


def vert_weights(zs, zt):
    """Linear weights from heights zs[n, ks] to zt[n, kt]; both increase with k."""
    k = (zs[:, None, :] <= zt[:, :, None]).sum(2) - 1
    k = np.clip(k, 0, zs.shape[1] - 2)
    z0, z1 = np.take_along_axis(zs, k, 1), np.take_along_axis(zs, k + 1, 1)
    return k, np.clip((zt - z0) / (z1 - z0), 0.0, 1.0)     # constant beyond the ends


def vinterp(a, k, w):
    return (1 - w) * np.take_along_axis(a, k, 1) + w * np.take_along_axis(a, k + 1, 1)


def free_cores():
    """Undo a binding to one core that libraries or the shell may have set before the fork.

    The kernel still limits the process to the cores that the job was given."""
    try:
        os.sched_setaffinity(0, range(os.cpu_count()))
    except (AttributeError, OSError):
        pass


def cores():
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()


def call_one_file(f):
    return one_file(f)          # set in main() before the workers start


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    for n in ("src-mesh", "pattern", "start", "end", "out"):
        p.add_argument("--" + n, required=True)
    p.add_argument("--tgt-mesh", help="default: terrain and levels of the source mesh")
    p.add_argument("--members", type=int, required=True)
    p.add_argument("--skip-missing", action="store_true",
                   help="leave out cycles with missing or truncated files instead of stopping")
    p.add_argument("--workers", type=int, default=1, help="members processed at the same time")
    p.add_argument("--first-member", type=int, default=1)
    p.add_argument("--every", type=int, default=6, help="hours between cycles")
    p.add_argument("--lead", type=int, default=6, help="forecast length in hours")
    p.add_argument("--lon0", type=float, required=True, help="grid centre")
    p.add_argument("--lat0", type=float, required=True)
    p.add_argument("--nx", type=int, default=512)
    p.add_argument("--ny", type=int, default=512)
    p.add_argument("--dx", type=float, default=3000.0, help="metres")
    p.add_argument("--average", type=int, default=1,
                   help="N: interpolate at dx/N, then average NxN blocks. Use when dx is N "
                        "times the source spacing, so small scales are removed, not aliased")
    a = p.parse_args()
    N = a.average

    # network grid, south to north (y_numbering: 1 in the SABER YAML)
    cx, cy = merc(a.lon0, a.lat0, a.lon0)
    X, Y = np.meshgrid(cx + (np.arange(a.nx * N) - (a.nx * N - 1) / 2) * a.dx / N,
                       cy + (np.arange(a.ny * N) - (a.ny * N - 1) / 2) * a.dx / N)
    xt, yt = X.ravel(), Y.ravel()

    def to_grid(f):
        """[point, channel] -> [channel, y, x], block averaged"""
        return f.T.reshape(-1, a.ny, N, a.nx, N).mean((2, 4))

    with netCDF4.Dataset(a.src_mesh) as s:
        lat, lon = np.degrees(s["latCell"][:]), np.degrees(s["lonCell"][:])
        hs = Interp(*merc(lon, lat, a.lon0), xt, yt)
        zi = hs(read(s, "zgrid", hs.keep))
        xs, ys = merc(lon[hs.keep], lat[hs.keep], a.lon0)
        sp = float(np.median(cKDTree(np.column_stack([xs, ys])).query(
            np.column_stack([xs, ys]), k=2)[0][:, 1])) / 1000
        ncell_src = len(lat)
    if hs.outside.any():
        raise SystemExit(f"{hs.outside.sum()} network points lie outside the source mesh; "
                         "the ensemble must cover the whole network grid")
    zs, ter_s = 0.5 * (zi[:, :-1] + zi[:, 1:]), zi[:, 0]

    with netCDF4.Dataset(a.tgt_mesh or a.src_mesh) as t:
        ht = Interp(*merc(np.degrees(t["lonCell"][:]), np.degrees(t["latCell"][:]), a.lon0),
                    xt, yt) if a.tgt_mesh else hs
        zi = ht(read(t, "zgrid", ht.keep))
        land = ht(read(t, "landmask", ht.keep))
    zt, ter_t = 0.5 * (zi[:, :-1] + zi[:, 1:]), zi[:, 0]
    nz = zt.shape[1]
    k, w = vert_weights(zs, zt)
    below = np.maximum(zs[:, :1] - zt, 0.0)               # depth below the source's lowest level

    print(f"source cell spacing about {sp:.1f} km; network grid {a.dx / 1000:.1f} km")
    if sp > 1.3 * a.dx / 1000:
        print("  NOTE: source is coarser than the grid. Interpolation adds no new detail, "
              f"so consider --dx {sp * 1000:.0f}")
    if a.dx / 1000 / N > 1.5 * sp:
        print(f"  WARNING: small scales will alias; use --average {round(a.dx / 1000 / sp)}")
    if a.tgt_mesh:
        print(f"network points outside the target mesh: {ht.outside.mean():.1%}, "
              f"farthest {ht.far / 1000:.0f} km  -> use at least this for "
              "'regional nn fill distance in km'")
    else:
        print("no target mesh: using terrain and levels of the source mesh")
    dz = ter_t - ter_s
    print(f"terrain difference target-source: rms {np.sqrt((dz**2).mean()):.0f} m, "
          f"max {np.abs(dz).max():.0f} m")

    t0, t1 = datetime.fromisoformat(a.start), datetime.fromisoformat(a.end)
    times = [t0 + timedelta(hours=h) for h in
             range(0, int((t1 - t0).total_seconds() // 3600) + 1, a.every)]
    files = [[a.pattern.format(time=T, valid=T + timedelta(hours=a.lead), member=m + a.first_member)
              for m in range(a.members)] for T in times]
    size = np.array([[os.path.getsize(f) if os.path.exists(f) else 0 for f in row] for row in files])
    if not size.any():
        raise SystemExit(f"No files found. First name tried: {files[0][0]}")
    bad = size < 0.9 * np.median(size[size > 0])             # missing or truncated
    if bad.any():
        print(f"{int((size == 0).sum())} files missing, {int((bad & (size > 0)).sum())} too small:")
        for T, row, b in zip(times, files, bad):
            if b.any():
                print(f"  {T:%Y-%m-%d %H}: {int(b.sum())} of {a.members}, "
                      f"first {row[int(b.argmax())]}")
        if not a.skip_missing:
            raise SystemExit("Stopped. Use --skip-missing to leave out these cycles")
        ok = ~bad.any(1)
        times, files = [[v for v, g in zip(w, ok) if g] for w in (times, files)]
        if not times:
            raise SystemExit("No complete cycle is left")
    print(f"{len(times)} complete cycles, {len(times) * a.members} files")

    nc_ = 4 * nz + 1
    shape = (len(times), a.members, nc_, a.ny, a.nx)
    print(f"states.npy {shape} = {np.prod(shape, dtype='f8') * 4 / 1e9:.1f} GB")
    os.makedirs(a.out, exist_ok=True)
    # the settings and the number of finished times allow a stopped run to continue
    path, log = os.path.join(a.out, "states.npy"), os.path.join(a.out, "progress.json")
    setup = {"times": [f"{T:%Y-%m-%dT%H}" for T in times], "shape": list(shape),
             "args": {k: v for k, v in vars(a).items() if k not in ("out", "skip_missing", "workers")}}
    done = 0
    if os.path.exists(log) and os.path.exists(path):
        with open(log) as fh:
            old = json.load(fh)
        if {k: old[k] for k in setup} == setup:
            done = old["done"]
            print(f"continuing after {done} finished times")
    out = open_memmap(path, "r+") if done else open_memmap(path, "w+", "f4", shape)
    offset, block = out.offset, int(np.prod(shape[2:])) * 4
    del out                      # plain writes below: a memory map is slow on parallel file systems
    out = open(path, "r+b")

    def record(n):
        with open(log + ".tmp", "w") as fh:
            json.dump({**setup, "done": n}, fh)
        os.replace(log + ".tmp", log)

    record(done)
    with open(os.path.join(a.out, "times.txt"), "w") as fh:
        fh.writelines(f"{i} {T:%Y-%m-%d_%H} + {a.lead} h\n" for i, T in enumerate(times))
    # The horizontal and vertical weights above are computed once and used for every file.
    global one_file

    def one_file(f):
        """Read, convert to analysis variables, interpolate -> [channel, y, x], seconds"""
        t0, t_read = time.time(), [0.0]

        def g(n):
            t1 = time.time()
            y = read(d, n, hs.keep)
            t_read[0] += time.time() - t1
            return y

        with netCDF4.Dataset(f) as d:
            if d.dimensions["nCells"].size != ncell_src:
                raise ValueError(f"{f} is not on the source mesh")
            T, q = analysis_tq(g, d.variables)
            T, q = hs(T), hs(q)
            u, v = hs(g("uReconstructZonal")), hs(g("uReconstructMeridional"))
            ps = hs(g("surface_pressure"))
        # hydrostatic surface pressure change for the terrain difference
        tv = (T[:, 0] + LAPSE * (zs[:, 0] - 0.5 * (ter_s + ter_t))) * (1 + 0.608 * q[:, 0])
        ps = ps * np.exp(-G * dz / (RD * tv))
        col = [vinterp(T, k, w) + LAPSE * below] + [vinterp(c, k, w) for c in (q, u, v)]
        rec = np.concatenate([c[:, ::-1] for c in col] + [ps[:, None]], 1)       # top first
        if not np.isfinite(rec).all():
            raise ValueError(f"non-finite values from {f}")
        r = to_grid(rec).astype("f4")
        return r, t_read[0], time.time() - t0

    # fork: the workers share the weights instead of copying them
    before = cores()
    free_cores()
    print(f"{a.workers} workers on {cores()} cores (bound to {before} at the start)", flush=True)
    pool = multiprocessing.get_context("fork").Pool(a.workers, free_cores) if a.workers > 1 else None
    for it, row in enumerate(files):
        if it < done:
            continue
        t0, t_write, t_file = time.time(), 0.0, []
        for im, (r, *sec) in enumerate(pool.imap(call_one_file, row) if pool else map(one_file, row)):
            t1 = time.time()
            out.seek(offset + (it * shape[1] + im) * block)
            out.write(np.ascontiguousarray(r).tobytes())
            t_write += time.time() - t1
            t_file.append(sec)
        t1 = time.time()
        out.flush()
        os.fsync(out.fileno())
        t_write += time.time() - t1
        record(it + 1)
        print(f"{times[it]:%Y-%m-%d %H} done ({it + 1}/{len(times)})  "
              f"{time.time() - t0:.0f} s; per file: read {np.mean(t_file, 0)[0]:.1f} s of "
              f"{np.mean(t_file, 0)[1]:.1f} s; write {t_write:.0f} s", flush=True)
    out.close()
    if pool:
        pool.close()
    static = to_grid(np.stack([ter_t / 1000.0, 2 * land - 1], 1))
    np.save(os.path.join(a.out, "static.npy"), static.astype("f4"))
    with open(os.path.join(a.out, "grid.json"), "w") as fh:
        json.dump({"nx": a.nx, "ny": a.ny, "dx": a.dx, "lon0": a.lon0, "lat0": a.lat0,
                   "projection": "mercator", "average": N, "levels": nz, "level_order": "top first",
                   "channels": ["air_temperature", "water_vapor_mixing_ratio_wrt_moist_air",
                                "eastward_wind", "northward_wind", "air_pressure_at_surface"]},
                  fh, indent=1)


if __name__ == "__main__":
    main()
