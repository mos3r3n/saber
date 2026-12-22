#!/usr/bin/env python3
"""Create the small TorchScript files used by the LatentDecoder tests.

The files are in the repository, so this script is only needed to change them. Run it with
a PyTorch version that still exports TorchScript (e.g. 2.12.1).

The networks are not trained. They are simple on purpose: a pointwise nonlinearity, a mixing
of channels and a bilinear refinement by 4. The increments are therefore smooth, about one
latent grid cell wide, and their amplitude depends on the background.
"""
import torch
import torch.nn.functional as F

REFINE = 4


class TestModel(torch.nn.Module):
    def __init__(self, names, levels, std, mix, ny, nx):
        super().__init__()
        w = torch.tensor(mix)                                       # [channel, latent channel]
        self.register_buffer("w", w[:, :, None, None])
        self.register_buffer("wi", torch.linalg.pinv(w)[:, :, None, None])
        self.register_buffer("std", torch.tensor(std)[None, :, None, None])
        self.register_buffer("shape", torch.tensor(
            [w.shape[0], ny * REFINE, nx * REFINE, w.shape[1], ny, nx]))
        self.register_buffer("names", torch.tensor(list(",".join(names).encode())))
        self.register_buffer("levels", torch.tensor(levels))

    def encode(self, x):
        return F.conv2d(F.avg_pool2d(x / self.std, REFINE), self.wi)

    def decode(self, z):
        y = F.conv2d(z + 0.5 * torch.tanh(z), self.w)
        return self.std * F.interpolate(y, scale_factor=float(REFINE), mode="bilinear",
                                        align_corners=False)


def create(filename, names, levels, std, mix, ny, nx):
    m = TestModel(names, levels, std, mix, ny, nx).eval()
    c, z = sum(levels), len(mix[0])
    torch.jit.trace_module(m, {"encode": torch.ones(1, c, ny * REFINE, nx * REFINE),
                               "decode": torch.ones(1, z, ny, nx)}).save(filename)


create("latent_quench.ts", ["air_temperature", "air_pressure_at_surface"], [3, 1],
       [1.0, 1.0, 1.0, 100.0],
       [[0.8, 0.6], [1.0, 0.0], [0.8, -0.6], [-0.6, 0.8]], ny=6, nx=8)
# Streamfunction at the 2 levels of the QG model, with a vertical correlation of 0.6
create("latent_qg.ts", ["x"], [2], [1.2e7, 1.2e7],
       [[0.894427, 0.447214], [0.894427, -0.447214]], ny=12, nx=20)
