"""Make latent_mesh.ts and latent_mesh.txt for latentMesh.cc: a small irregular mesh with a random model.

  python create_mesh_test.py          needs torch 2.12.1, scipy, and ../../tools/latent

A larger case, not in the repository: create_mesh_test.py FOLDER RADIUS_KM SPACING_KM LEVELS LATENT
"""
import os
import sys
import tempfile
from types import SimpleNamespace

import netCDF4
import numpy as np
import torch
from scipy.spatial import Delaunay

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "..", "tools", "latent"))
import prepare_mesh as P  # noqa: E402
import train_ae_b as T  # noqa: E402
import train_mesh_b as M  # noqa: E402

rng = np.random.default_rng(0)
torch.manual_seed(0)
arg = sys.argv[1:] or [here, 130, 7, 3, 4]
here = arg[0]
R, half, h, nz, nl, p = P.R, float(arg[1]) * 1e3, float(arg[2]) * 1e3, int(arg[3]), int(arg[4]), 3
g = np.arange(-half, half + h, h)
x, y = np.meshgrid(g, g)
x = x + (np.arange(len(x)) % 2)[:, None] * h / 2
x, y = (q.ravel() + rng.normal(0, 0.1 * h, q.size) for q in (x, y))
q = rng.permutation(np.where(np.hypot(x, y) < half)[0])
x, y = x[q], y[q]
lon, lat = 102 + np.degrees(x / R), 1.2 + np.degrees(y / R)
with tempfile.TemporaryDirectory() as tmp:
    f = os.path.join(tmp, "mesh.nc")
    with netCDF4.Dataset(f, "w") as d:
        d.createDimension("nCells", len(x))
        d.createVariable("lonCell", "f8", ("nCells",))[:] = np.radians(lon)
        d.createVariable("latCell", "f8", ("nCells",))[:] = np.radians(lat)
    info = P.mesh_info(f, 10.0, 102.0, 1.2)
    np.savez(os.path.join(tmp, "mesh.npz"), **info)
    mesh = M.Mesh(tmp, p)
nc, size = 4 * nz + 1, p * p * (4 * nz + 1)
E = torch.linalg.qr(torch.randn(size, nl))[0].T
D = torch.randn(size, nl * 9) * 0.1
model = M.Model(mesh, E, D, torch.ones(nc))
lag = torch.arange(24)
lag = torch.minimum(lag, 24 - lag).float()
# correlation with links between the channels that are not symmetric in space
shift = torch.stack([torch.roll(torch.exp(-(lag[:, None] ** 2 + lag ** 2) / w), (s, 1 - s), (0, 1))
                     for w, s in ((3 + k % 4, k % 2) for k in range(nl))])
f = torch.fft.fft2(shift + 0.0)
g = torch.randn(nl, nl) * 0.4 + torch.eye(nl)
f = torch.einsum("ab,byx->abyx", g.to(f.dtype), f)
r = torch.fft.ifft2(torch.einsum("abyx,cbyx->acyx", f, f.conj())).real
r = r / r[:, :, 0, 0].diagonal().sqrt()[:, None, None, None] / r[:, :, 0, 0].diagonal().sqrt()[:, None, None]
corr = T.LatentCorrelation(*T.root_kernels(r, 3, 2)[0], mesh.ly, mesh.lx)
s = np.linspace(0, 1, nz)
mean = np.r_[200 + 100 * s, 1e-5 + 0.017 * s ** 2, np.full(2 * nz, 2.0), 1.0e5]        # top first, as latentMesh.cc
data = SimpleNamespace(mesh=mesh, nc=nc, std=torch.ones(nc, 1, 1))
edge = torch.from_numpy(info["edge"]) / 30e3
b = M.Bundle(data, model, corr, torch.ones(nc, mesh.n), edge.clamp(max=1), mean,
             ["air_temperature", "water_vapor_mixing_ratio_wrt_moist_air", "eastward_wind",
              "northward_wind", "air_pressure_at_surface"], [nz] * 4 + [1]).eval()
s = torch.from_numpy(mean).float()[None, :, None, None].expand(1, nc, 1, mesh.n).clone()
torch.jit.trace_module(b, {"encode": s, "decode": b.encode(s)}).save(os.path.join(here, "latent_mesh.ts"))
b = b.double()
z = b.encode(s.double())
k = torch.arange(mesh.ly * mesh.lx).double().reshape(1, 1, mesh.ly, mesh.lx)
dz = torch.sin(1 + k + 0.37 * torch.arange(nl).double()[None, :, None, None])
ref = T.jvp(b.decode, (z,), (dz,))[1][0, :, 0].numpy()
tri = Delaunay(np.column_stack([x, y])).simplices
with open(os.path.join(here, "latent_mesh.txt"), "w") as fh:
    print(mesh.n, len(tri), nz, nl, mesh.lx, mesh.ly, 102.0, 1.2, file=fh)
    np.savetxt(fh, np.column_stack([info["lon"], info["lat"]]), "%.12g")
    np.savetxt(fh, tri, "%d")
    np.savetxt(fh, ref, "%.7g")
print(mesh.n, "cells, latent grid", mesh.lx, mesh.ly)
