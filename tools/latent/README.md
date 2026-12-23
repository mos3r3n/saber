# Latent (autoencoder) background error for SABER

`LatentDecoder` is an outer block applying the Jacobian G of an autoencoder's decoder,
linearized at the background: B = G(xb) G(xb)^T. The latent variance is stored in the model
file, so the central block is `ID`.

1. `regrid_mpas.py`: MPAS ensemble (6-h forecasts) -> training grid
2. `train_ae_b.py stats | train | bz | check | export`: writes `latent_b.ts`
3. `hybrid_b_latent.yaml`: example hybrid B for MPAS-JEDI 4.0.1

Full documentation, job scripts and tests of these tools: https://github.com/mos3r3n/MPAS-LDA

`check` compares the network with EOFs on independent times: by variable, by wavelength, for the
strongest 1% of cells, and for one case (`case.png`; choose it with `--case TIME MEMBER1 MEMBER2`).
`train --steps 0` keeps the plain EOF model.

## Build
With the mos3r3n/mpas-bundle branch `feature/latent-decoder-4.0.1`, add `-DBUNDLE_TORCH=ON`: the
bundle then provides libtorch. Otherwise, the block is compiled only when libtorch is given: add `-DTorch_ROOT=/path/to/libtorch` to the
ecbuild command of the bundle. For a pip install, this is the `torch` package directory.
Run `export` with the same PyTorch version.

## Notes
- Requires `state variables to inverse` in the `interpolation` block; without it xb is not regridded.
- Analysis variables that are not in the network (e.g. hydrometeors) get zero covariance from
  this block; another hybrid component must supply theirs.
- The network runs on MPI rank 0 (fields are gathered and scattered). SABER links CPU libtorch only.
- `single precision: true` is faster, but may fail strict adjoint tests.
- `saber outer blocks` are listed from the latent side to the model side: `LatentDecoder` first,
  then `interpolation`, then any model-side `StdDev`.

## Tests
    cd <build>/saber/test/latent && ctest

- `saber_latent_quench_1`, `_2`: adjoint test and point response on 1 and 2 MPI tasks
- `saber_latent_wrong_grid`: a grid that does not match the network gives a clear error
- `saber_latent_qg_3dvar`: 3D-Var with the OOPS QG model, two outer loops. QG passes its grid as an
  unstructured mesh, so this also covers the interpolation. It needs OOPS in the same bundle.

The tests are built with Torch only. They need no jedi-model-data and no Python.
