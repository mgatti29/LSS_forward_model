# Tests and validation of the directional spherical scattering statistics (`LSS_forward_model/summary_statistics_gpu.py`, part 1)

Definitions, symmetries, counts and design decisions: `ESTIMATOR_SPEC.md`.  All scripts need the GPU environment of
`../../slurm/GPU_ENVIRONMENT.md` (the numpy backend runs on any CPU) and `SPHERICAL_ST_REPO` (somapy).

| script | what | where |
|---|---|---|
| `validate_dst.py small [--backend numpy|jax] [--refine 1|4]` | NSIDE 128: real option = somapy `from_alm(a, b)` for all ordered pairs (1e-14); batched = per-map reference (1e-15); D11 diagonal identity; (conjugate) exchange identities; Re(complex W) = real W; coefficient counts (8582 / 15566 / 77830) | CPU or GPU, minutes |
| `independent_check.py` | every family recomputed from wavelet maps evaluated with `ducc0.totalconvolve` (no shared code), real and complex, masked sky: <= 6e-12 | CPU, ~10 min |
| `ensemble_dst.py OUT --kind mocks|gauss --n 100` | validation ensembles (historical Gower St DES Y6 mocks; correlated Gaussian tomographic fields with the mock spectra) for all variants | GPU |
| `analyse_ensemble.py ENSEMBLE OUT.json` | Gaussian: D01, C01 and imaginary parts vanish (z-scores); mocks: refine 4 vs 1, full sphere vs row cut, complex vs real in units of the across-simulation scatter | CPU |
| `estimator_counts.py` | exact orbit enumeration of the coefficient counts | CPU |
| `../test_measure_gpu.py SIM OUT` | driver regression: driver output = direct computation, labels, hashes, restart | GPU |
- `analyse_convergence.py ENSEMBLE_DIR OUT_JSON`: refine (1/4/8) and row-padding (0/1/3/8 deg vs full sphere) comparisons in units of the across-simulation scatter (ESTIMATOR_SPEC.md section 13).
