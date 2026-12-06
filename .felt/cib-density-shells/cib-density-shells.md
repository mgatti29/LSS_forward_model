---
name: CIB foreground — density shell architecture for NERSC
status: active
tags: [investigation]
outcome: |-
    Lognormal density shells above z=2 are not saved but are exactly reproducible from deterministic seeds, cosmological parameters, and code version; a CIB projection can reuse them without recomputing CMB convergence.
created-at: 2026-12-06
updated-at: 2026-12-06T20:07:58.779260502Z
id: 01M96FH41T1Z3K74G3610C6N51
---

Investigation for the approximate CIB foreground model in the CMB-lensing SBI analysis. The goal is to generate frequency-dependent CIB maps sharing the same underlying density realization as the existing CMB convergence maps, without recomputing them.

## Shell architecture

The Gower Street lightcone is sliced into 100 radial shells (`z_values.txt`), from z=49 (step 1) down to z=0 (step 100). Two regimes:

- **76 native N-body shells** (indices 0–75 in low-to-high-z order, z_values steps 25–100): z < 1.987. Built from PKDGRAV particle data.
- **24 lognormal shells** (indices 76–99, z_values steps 1–24): z = 1.987 → 49. No particle files; generated on the fly by `add_shells()` during baryonification.

Of the 76 native shells, 58 (indices 0–57) undergo baryonification; the remaining 18 (indices 58–75) are beyond the halo catalogue redshift cut.

## Two independent sets of lognormal fields

### 1. Baryonification lognormal shells (`add_shells`)

- **Code**: `LSS_forward_model/maps.py:add_shells()` (line 25)
- **Seed**: `stable_seed(sim_id, 'lognormal shells')` where `sim_id` = e.g. `"runsW/run001"`
- **Seed formula**: `int.from_bytes(SHA256(sim_id + '|lognormal shells')[:8], 'big') % (2^32 - 1)`
- **Resolution**: NSIDE = 1024
- **Physics**: CAMB angular power spectra (density only: `counts_density=True`, all other source terms off), Limber above l=100, lmax = 2048
- **Field generation**: GLASS `gaussian_fields` + `generate` with `ncorr=3` cross-shell correlations, producing correlated lognormal overdensity maps (δ)
- **Shell windows**: from the z_values.txt geometry (steps 1–24), passed as `missing_shells` from the `shells` list built by `baryonify_density_shells`
- **Output**: 24 HEALPix maps (δ at NSIDE 1024), stored transiently in the `delta_b` array but **not saved separately**
- **Called from**: `make_mocks.py` line 649–655 via `baryonify_density_shells()`

### 2. CMB kappa ladder shells (`coshirex.ladder_kappa`)

- **Code**: `LSS_forward_model/coshirex.py:ladder_kappa()` (line 213)
- **Seed**: `stable_seed(sim_id, 'kappa_cmb')`
- **Resolution**: NSIDE = 2048
- **Physics**: 100 shells uniform in scale factor from z=1.987 to z=1100, lognormal with shift=1, Born-approximation convergence weighting
- **Field generation**: independent shells (Limber, `l_exact=0` default), each synthesised as exp(g − σ²/2) − 1
- **Output**: a single κ map (Born-weighted sum), **not individual shells**. Saved as `kappa_cmb_2048_*.npy`.
- **Called from**: `make_mocks.py` line 667–668 via `make_kappa_cmb()`

## Which shells matter for CIB

CIB emission peaks at z ~ 1–3 with a tail to z ~ 5–6. The relevant density fields are:

- **z < 2**: native N-body shells. The particle files are cleaned up after baryonification, but the baryonified density is in `delta_b_1024_{0,1}.npy` (~4.7 GB each). These are excluded from LADON transfer due to size.
- **z > 2**: the **add_shells** lognormal set (set 1 above). These are the actual density contrast maps (δ at NSIDE 1024), suitable for weighting by a CIB emissivity kernel j_ν(z) to produce frequency-dependent CIB maps.

The **coshirex ladder** (set 2) is **not suitable** for CIB: it produces only the Born convergence contribution (a single κ sum), not individual density shells, and uses a different shell discretisation (100 shells uniform in scale factor vs. the 24 z_values shells).

## Reproducibility

Both lognormal shell sets are **exactly reproducible** given:

1. **Seed**: deterministic via `stable_seed(sim_id, purpose_string)` — SHA-256 hash, no external state
2. **Cosmological parameters**: per-simulation `control.par` → CAMB parameters
3. **Shell geometry**: `z_values.txt` (100 shells, same for all sims) + which indices are "missing" (always indices 76–99, steps 1–24)
4. **Code version**: the `mocks_done.json` in each simulation records the code hash at production time
5. **Library versions**: GLASS, CAMB, NumPy (for RNG compatibility)

The delta_b arrays are saved on Hypatia but are too large for bulk transfer (~4.7 GB × 2 draws × 829 LCDM sims ≈ 7.8 TB). Regenerating only the 24 lognormal shells is fast (minutes per sim) and requires no particle data.

## Strategy for NERSC

To generate CIB maps sharing the same density realization as the existing CMB convergence maps:

1. **Transfer to NERSC** (small files, < 1 MB per sim):
   - `control.par` — cosmological parameters
   - `z_values.txt` — shell geometry (same for all sims, one copy)
   - `kappa_cmb_2048_meta.json` — records z_start, shell indices, transfer coefficients
   - `mocks_done.json` — code version hash
   - `nbodykit_cosmology.txt` — backup cosmology reference

2. **Transfer code**:
   - `LSS_forward_model/maps.py` (specifically `add_shells` function)
   - `LSS_forward_model/coshirex.py` (for reference, though not needed for CIB)
   - `Projects/des_decade_run/make_mocks.py` (`stable_seed` function)
   - Pin GLASS and CAMB versions to match production

3. **On NERSC, for each simulation**:
   - Reconstruct CAMB parameters from `control.par`
   - Call `add_shells(camb_pars, nside_maps=1024, missing_shells=<steps 1–24>, seed=stable_seed(sim_id, 'lognormal shells'))`
   - This yields 24 density maps (δ) at z > 2, identical to those used in production
   - Apply CIB emissivity kernel j_ν(z) × δ(n̂, z) × dχ for each frequency band
   - Sum over shells to get frequency-dependent CIB maps at NSIDE 1024

4. **For z < 2 CIB contribution**:
   - Option A: Transfer delta_b files for a subset of sims (validation)
   - Option B: Use the N-body particle shells directly (requires PKDGRAV lightcone data, not on NERSC)
   - Option C: Generate independent lognormal realisations for z < 2 (breaks correlation with the kappa maps — may be acceptable for an approximate model)

## Key file paths on Hypatia

- Code: `/share/lustre/mgatti/lfm_opt/LSS_forward_model/maps.py` (add_shells at line 25)
- Code: `/share/lustre/mgatti/lfm_opt/LSS_forward_model/coshirex.py` (ladder_kappa at line 213)
- Driver: `/share/lustre/mgatti/lfm_opt/Projects/des_decade_run/make_mocks.py` (stable_seed at line 104)
- Shell geometry: `/share/lustre/mgatti/mocks/runsW/run001/z_values.txt` (100 shells, all sims share this)
- Kappa metadata: `/share/lustre/mgatti/mocks/runsW/run001/kappa_cmb_2048_meta.json`
- Example control.par: `/share/lustre/mgatti/mocks/runsW/run001/control.par`
- Completed delta_b: `/share/lustre/mgatti/mocks/runsW/run001/delta_b_1024_{0,1}.npy` (~4.7 GB each)
