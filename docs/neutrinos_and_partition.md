# Neutrino lensing source and source-redshift partition (production baseline 2026-12-23)

This document covers two production defaults, adopted by user decision on 2026-12-23
(knowledge base: `weak-lensing/pipeline/neutrino-lensing-prescriptions/production-baseline-decision`):

1. **Shell partition.** The source n(z) is split over the lightcone shells with
   `glass.shells.partition(..., method="restrict")`. The legacy method `nnls` stays available as an explicit option.
2. **Neutrino lensing source**, chosen per simulation convention:
   - **TF runs** keep total matter.
   - **CLASS/CONCEPT runs** use the cold-matter field plus the exact phase-matched linear neutrino field.

Both are applied in `LSS_forward_model/maps.py` and `LSS_forward_model/nu_reconstruction.py`, and driven by
`Projects/des_decade_run/make_mocks.py`.

## 1. Partition: `restrict` (default) and `nnls` (legacy)

`maps.apply_nz_shifts_and_build_shells` and `maps.build_shell_windows_and_partitions` take
`partition_method="restrict"` by default.
- **What restrict computes.** The weight of shell i in bin t is the integral of the (shifted) n_t(z) over the shell's
  top-hat window. This is exact for the non-overlapping unit-weight windows built here, and there is no weight
  outside the n(z) support.
- **What nnls did.** `nnls`, the method of every production up to `des_decade_v0.4`, solves a non-negative
  least-squares fit. Its weights sum to 1 but are displaced in redshift.

Shell weights for the four production mean n(z) on the Gower St shells (`e2e2/analysis/partition_zbar.json`):

| sample | zbar restrict − nnls, bins 1–4 | restrict − exact mean z |
|---|---|---|
| DES Y6 | −0.0146, −0.0129, −0.0103, −0.0073 | ≤ 4e-4 |
| BFD | −0.0149, −0.0125, −0.0099, −0.0063 | ≤ 5e-4 |
| DECADE NGC | −0.0156, −0.0139, −0.0119, −0.0100 | ≤ 1e-4 |
| DECADE SGC | −0.0156, −0.0139, −0.0119, −0.0100 | ≤ 2e-4 |

So nnls placed each bin about 0.006–0.016 high in redshift. That is comparable to the DECADE dz priors (σ 0.010–0.016).

The partition enters these quantities:
- the lensing source weights;
- the SC weights (`source_clustering.shell_bias`, with its pivot zbar);
- the NLA/halo-IA projection.

The lensing *planes* do not depend on it.

## 2. Neutrino lensing source

GLASS normalises the convergence with 3/2 Ω_m, where Ω_m is CAMB `omegam` and includes massive ν. The Born sum is
linear in δ. So the physical source Ω_cb δ_cb + Ω_ν δ_ν is obtained by lensing

    delta_lens = f_cb delta_cb + f_nu(a) delta_nu,
    f_cb = Omega_cdm+b(CLASS) / Omega_m(CAMB),
    f_nu(a) = rho_ncdm(a) a^3 / (rho_crit,0 Omega_m(CAMB))     (all massive species, each with its own density)

The physical background, distances, shell windows, IA tidal fields, SC and cosmological labels are unchanged.

`--nu-lensing` (make_mocks; `maps.NeutrinoLensingSource` mode) takes these values:

| value | meaning | when |
|---|---|---|
| `auto` (default) | resolved per simulation by `nu_reconstruction.resolve_nu_lensing` | production |
| `omega_m` | delta_lens = delta (total matter). The legacy production behaviour for every run. | TF runs (auto); legacy reproduction |
| `cb_recnu` | f_cb δ_cb + f_ν δ_ν^rec (exact phase-matched linear ν) | CLASS runs with the reconstruction inputs (auto) |
| `cb` | f_cb δ_cb (Nicola Ω_cb-only; no ν term) | fallback for CLASS runs without the inputs (WARNING + metadata `fallback: true`) |
| `cb_linnu` | f_cb δ + f_ν R_CAMB δ | **deprecated**, diagnostic only. CAMB uses 3 degenerate ν, which is wrong for normal-hierarchy CLASS files. Not supported for κ_CMB. |

**How the convention is detected** (`nu_reconstruction.simulation_convention`, from control.par):
- **CLASS** = `bClass = 1` + `achClassFilename`. The particles are cdm+b, the massive ν are linear and the gauge is N-body.
- **TF** = `achTfFile`. The particles are total matter.
- Anything else raises.
- A CLASS-type request on a TF run raises. The CLASS correction is never applied to TF runs.
- Suites: runsW, runsX and runs3A are TF; runsT, U, V, 3B and the GowerSt2 Fiducial runs are CLASS.

**Reconstruction inputs** (`reconstruction_inputs`):
- control.par with iSeed, dBoxSize, nGrid, dNormalization, dSpectral and achClassFilename, with bFixedAmpIC = 0 and
  dRunning = 0;
- z_values.txt;
- the CLASS HDF5, holding `perturbations/{delta_cdm+b, delta_ncdm[i], a, k}`, `background/{a, H, rho_crit, rho_ncdm[i]}`
  and `Omega_cdm+b`, `Omega_ncdm[i]`.

### Reconstruction (`nu_reconstruction.LinearNeutrinoLightcone`)

- **Formula.** δ_X(k, a) = W(k) ζ(k) T_X(k, a). W is the PKDGRAV3 white noise of iSeed: a compiled extract of
  whitenoise.cxx plus RngStream, bit-identical to PKDGRAV and grid-independent. T_X is the CLASS transfer function
  (N-body gauge). δ_ν is the ρ-weighted sum over every `ncdm[i]`.
- **Lightcone.** It is projected with the run's lightcone geometry: observer at the box corner, replicas, shell edges and
  r²dr weights of z_values.txt (box units, so either unit dialect works), linear in a between the shell-boundary epochs.
- **Defaults.** Grid 256³, rays at NSIDE_ν 256, dr 4 Mpc/h. The result is kept as alm (lmax 767) and upsampled
  harmonically to the analysis NSIDE.
- **Process isolation.** It runs in a fresh subprocess (`nu_isolate=True`), so the parent that later forks worker pools
  holds no OpenMP state (libgomp is not fork-safe).
- **Reuse.** It is built once per simulation (`make_mocks.process_sim`, `nu_source_for`) and reused by every
  baryonification draw, sample, rotation and κ_CMB. It is never written as a product.
- **Which shells get δ_ν.** Only shells whose δ_b was built from simulation particles receive δ_ν^rec, because only they
  share the N-body phases. `make_mocks.particle_shells` decides, in this order:
  1. `delta_b_1024_shells.json`, written by the baryons stage since this release, lists the particle-based and the
     lognormal steps of δ_b. It is used as is.
     - If it disagrees with the particle files present at mocks time (a file extracted later, or one deleted by
       cleanup), the run logs a WARNING and the side-car still decides.
  2. Without a side-car (δ_b of earlier releases, legacy-catalogue δ_b), the shells with a particle file present now
     (simulation directory or `out/_lightcone`) are used. The run logs a WARNING that this is correct only if the
     lightcone files are unchanged since baryonification. This holds on NERSC Gower St, where the files live in the
     simulation directory and are never removed.
  3. With no particle files at all (Hypatia mocks stage after `--cleanup`), the z ≤ 2 shells that the baryons stage
     extracts are used. On Hypatia δ_b z > 2 was lognormal because only those steps are extracted.

  The choice and any warning are recorded in the mock provenance (`nu_lensing.nu_shell_basis`). All-zero shells beyond
  the replicas get no δ_ν.
- **Synthetic shells.** These are the Gaussian/lognormal fillers without particles, e.g. every z > 2 WL shell in the
  Hypatia layout, or Gower St steps 1–13 at NERSC. They are statistically cb-like and independent of the N-body phases,
  so they get the linear response f_ν(a) R(k, a) δ instead, with R = T_ncdm/T_cdm+b of the run's CLASS file at
  k = (ℓ+½)/χ(z_eff).
  - This is exact in linear theory and is applied for z_eff ≤ 4.
  - The CLASS file tabulates k ≥ k_min ≈ 2π/L. Below that, R is held at its k_min value, which is ℓ ≲ 18 at z = 3.
  - z_eff > 4 fillers get f_cb only (no WL kernel there).

### Baryonification and κ_CMB

- **Baryonification** acts on the cold-matter (particle) shells only. The ν term is added at the projection stage.
  Existing δ_b shells (`delta_b_1024_*.npy`) and tSZ maps are reused unchanged.
- **κ_CMB native part** (`maps.make_kappa_cmb`, z_far ≤ 2): the DMO counts, the Δ_b baryon term and the edge term are
  scaled by f_cb, and the Born-weighted κ_ν = Σ_i q_i f_ν δ_ν,i is added.
- **κ_CMB ladder** (coshirex lognormal ladder above z_start = the upper edge of the last native shell, about 1.95–1.97):
  it is CAMB `delta_tot`, keeps its Ω_m normalisation and is not rescaled. Neutrinos are therefore not double counted.
  The result is f_cb (κ_old − κ_ladder) + κ_ν + κ_ladder.
- **Metadata.** `kappa_cmb_2048_meta.json` records `nu_lensing` {mode, f_cb, nu_shells, ladder_rescaled false,
  native_without_nu}, `nu_lensing_resolution` and `git`.
- **Re-baryonification.** None is needed: `--stage baryons` with existing δ_b recomputes only κ_CMB.

### Non-production drivers

`Projects/RR2/` (generate_mocks*.py) and the `Projects/sc_noise_unified/` helpers (mc.py, analytic.py, c2_test.py,
ia_check.py) are **not production**. They call `apply_nz_shifts_and_build_shells` / `compute_lensing_fields` directly.
- They inherit the new partition default (`restrict`) silently.
- RR2 calls `compute_lensing_fields` without `nu_lensing`, i.e. with the total-matter (omega_m) source.
- They record neither the partition method nor the ν mode.

To reproduce their earlier results, pass `partition_method='nnls'`. Production mocks come only from
`Projects/des_decade_run/make_mocks.py`, which records both.

## 3. Metadata

Every mock's `provenance` records:
- `partition_method`;
- `nu_lensing`: the NeutrinoLensingSource meta. It holds mode, f_cb, f_ν and Ω's, plus `resolution` {requested, mode,
  convention, reason, fallback}. For cb_recnu it also holds nu_shells, nu_synthetic_shells and `reconstruction`
  {seed, class_file, ncdm Ω's, grid, nside, dr, lmax, species, steps, f_nu per step, timing};
- `simulation_convention`;
- `git` (commit, with `+dirty` for uncommitted changes to tracked *.py, *.c, *.cpp, *.h, *.conf, *.json or *.sh files;
  tracked `__pycache__/*.pyc` are ignored) and `git_dirty`.

The same information is recorded in these files:
- `mocks_done.json` and `baryons_done.json` (`config`);
- `kappa_cmb_2048_meta.json` (with `git` and `git_dirty`);
- `delta_b_1024_shells.json` (the lognormal and particle steps of δ_b, written when baryonifying);
- `mocks_config.json`, one per output directory.

The measurement code reads the mocks unchanged, so statistics inherit this provenance through the mock files.

## 4. Backward compatibility

- **Legacy reproduction.** `--partition-method nnls --nu-lensing omega_m` reproduces des_decade_v0.4 (0b34a7a).
  - The shell weights, mean redshifts and lensing fields of a test case are bit-identical
    (`tests/test_nu_partition_baseline.py::test_legacy_mode_bit_identical`, fixtures
    `tests/fixtures/nu_baseline/legacy_v0.4.json` and `legacy_9084e43.json`: v0.4 and the LPoR head 9084e43, κ_CMB included).
  - The nnls weights change in the last bits with the BLAS thread count, as in v0.4 itself.
  - Mocks additionally carry the provenance keys above.
- **One configuration per output directory.** `make_mocks.check_mocks_config` refuses to mix configurations:
  - A directory with `mock_*.npy` but no `mocks_config.json` holds legacy mocks (nnls + omega_m). It accepts only the
    legacy options.
  - New productions must use new versioned output directories (`--out-root`).
- **Retained products.**
  - Existing ΛCDM and legacy TF mocks made with nnls are retained (user decision).
  - CLASS-mode mocks are regenerated with the new defaults, without re-baryonification.
- **Calibration products** built with nnls:
  - SC removal v2 products: data-derived and partition-independent.
  - lpor_v2 SC noise normalisation: analytic per realisation, recomputed per mock with the mock's own weights.
  - Measurement reference binning (`measure/config/reference/v1`): fixed edges, still valid.
  - Halo-IA prior and IA calibration: calibrated on mocks whose IA/SC pivots used nnls weights, i.e. zbar 0.006–0.016
    high. This shifts the pivot redshift of the SC slope s_t and of the IA z-dependence by that amount. The effect is
    contained in the measured restrict − nnls mock differences (matched-mock comparison, KB
    `weak-lensing/pipeline/neutrino-lensing-prescriptions/abcde-matched-mock-comparison`).
  - None of these products is invalidated or rebuilt.

## 5. Validation

**Regression tests:** `tests/test_nu_partition_baseline.py`. They take about 2 min on a NERSC node with pyccl_env:
`PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 python -m pytest -q tests/test_nu_partition_baseline.py`. They cover:
- the convention and auto resolution: TF runs3A/run001 → omega_m; Fiducial NH (3 species) and runsU (1 species) →
  cb_recnu; a CLASS run without the CLASS file → cb fallback; CLASS requests on TF → error;
- restrict exactness and support, row sums and zbar, with nnls kept;
- legacy bit identity;
- white-noise determinism and grid independence, a δ_ν checksum, and in-process = subprocess;
- phase recovery r(ℓ) > 0.97 (true seed) and |r| < 0.25 (wrong seed) against the pilot shells;
- the κ_CMB transition: no gap/overlap at z_start, the ladder called unchanged, ν only on the native shells,
  native × f_cb;
- the synthetic-shell response;
- the `mocks_config.json` guard;
- the exact-ν shell basis (`delta_b_1024_shells.json` side-car, legacy and mismatch warnings).

**Physics validation** (KB `weak-lensing/pipeline/linear-nu-lightcone-reconstruction`, `.../cmb-lensing-highz-transition`,
`.../abcde-matched-mock-comparison`):
- **Reconstruction.** It reproduces the validated pilot κ_ν per bin to a relative rms of 1e-7 to 2e-7. It recovers the
  run's phases with r(ℓ) = 0.98–0.996 at ℓ 2–100 on z < 1 shells (Fiducial).
- **WL.** The current omega_m source is high by ~(Ω_m/Ω_cb)²; cb_recnu removes this to ≤ 0.2%.
- **κ_CMB, full kernel against continuous total-matter Limber.**

  | run | as produced | with cb_recnu on the native part |
  |---|---|---|
  | runsU/run067 | +1.0 to +1.7% | ≤ 0.2% |
  | Fiducial | +0.2 to +0.6% | ≤ 0.2% |

  The ≤ 0.2% holds at ℓ ≥ 30. At ℓ < 30 the box limits the ν term.
  - The 500 Mpc/h runsU box has no modes with k < k_f = 0.0126 h/Mpc, which is where δ_ν/δ_cb is largest. On run067
    the exact ν term therefore adds +0.6% to κ_CMB power, against +2.0% (ℓ 2–10) and +1.0% (ℓ 10–30) in Limber theory.
  - That +0.6% is the native-only +1.13% times the realised native share, about 0.51.
  - The apparent D/A ≈ theory there partly compensates between the C/A and D/C offsets, so it is not independent
    evidence. The realisation identities and ℓ ≥ 30 are the evidence.

- **Cost.** The reconstruction takes 49 s wall in the subprocess (17 s compute) and 1 GB peak, once per simulation.
  Each draw adds one harmonic upsampling per ν shell, inside the lensing-field step.
