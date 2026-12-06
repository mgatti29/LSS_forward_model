---
name: CIB foreground — density shell architecture for NERSC
status: active
tags: [investigation]
outcome: |-
    The add_shells lognormal fields (z>2) contribute ~4% of the WL signal for DES Y6 bin 3 but are uncorrelated with the CMB κ (which uses an independent coshirex ladder). For CIB × WL cross-correlation, the z<2 N-body density dominates; for CIB × κ_CMB at z>2, the coshirex ladder seeds must be used. Neither lognormal set is saved, but both are exactly reproducible.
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

## Source n(z) and WL kernel extent

The WL projection is **not** explicitly truncated at z=2. `compute_lensing_fields` (maps.py:931) processes ALL 100 shells — the multi-plane convergence accumulates through every shell, and the shear γ at each shell is used in `make_WL_sample` weighted by the source n(z).

The IA is truncated at Z_MAX_IA = 2.0 (halo lightcone built to z<2), but gravitational lensing extends to z~49.

**Fraction of n(z) weight above z=2 (mean n(z), ≥1% of peak):**

| Sample   | Bin 0  | Bin 1  | Bin 2  | Bin 3  |
|----------|--------|--------|--------|--------|
| DESY6    | 1.6%   | 0.3%   | 0.6%   | **4.0%** |
| BFD      | 1.6%   | 1.2%   | 0.8%   | **7.3%** |
| NGC      | 0%     | 0%     | 0%     | 0%     |
| SGC      | 0%     | 0%     | 0%     | 0%     |

DESY6 bin 3 peaks at z≈1.18 and extends to z≈2.8. BFD bin 3 peaks at z≈1.19, extending to z≈2.8. DECADE (NGC/SGC) is entirely below z≈1.6.

The z>2 lognormal density from add_shells contributes to the WL shear for DESY6/BFD bin 3, but only through the small n(z) tail. The lognormal approximation is adequate for this weight.

## Two independent sets of lognormal fields

### 1. Baryonification lognormal shells (`add_shells`)

- **Code**: `LSS_forward_model/maps.py:add_shells()` (line 25)
- **Seed**: `stable_seed(sim_id, 'lognormal shells')`
- **Resolution**: NSIDE = 1024
- **Physics**: CAMB Cls (density only), Limber above l=100, lmax=2048. GLASS correlated lognormal fields (ncorr=3).
- **Shell geometry**: 24 shells from z_values.txt steps 1–24, same as N-body shell boundaries.
- **Output**: 24 HEALPix δ maps stored in delta_b array, NOT saved separately.
- **Used by**: `compute_lensing_fields` → WL shear (small weight for DES bin 3/4). NOT used by make_kappa_cmb.

### 2. CMB kappa ladder shells (`coshirex.ladder_kappa`)

- **Code**: `LSS_forward_model/coshirex.py:ladder_kappa()` (line 213)
- **Seed**: `stable_seed(sim_id, 'kappa_cmb')`
- **Resolution**: NSIDE = 2048
- **Physics**: 100 shells uniform in scale factor from z=1.987 to z=1100. Independent lognormal fields (Limber, l_exact=0). Born convergence weighting.
- **Output**: a single κ map (Born-weighted sum of all 100 shells). Individual density fields are NOT retained.
- **Used by**: `make_kappa_cmb` only.

**These two sets are uncorrelated** — different seeds, different shell geometry, computed independently.

## What the production code actually does

1. **Baryonification** (`baryonify_density_shells`): produces delta_b (100 shells at NSIDE 1024). Native shells get baryonified; z>2 shells get lognormal density from add_shells.

2. **WL shear** (`compute_lensing_fields` → `make_WL_sample`): multi-plane convergence through ALL 100 shells of delta_b, weighted by per-bin n(z). The z>2 lognormal shells contribute ~4% (DESY6 bin 3) or ~7% (BFD bin 3) of the signal.

3. **CMB κ** (`make_kappa_cmb`): reads raw PARTICLE shells at NSIDE 2048 for z<2 (bypasses delta_b entirely for the DMO map), then adds independent coshirex ladder for z>2. The delta_b lognormal fields are used ONLY for the baryon correction term at z<1.5, not for the high-z κ contribution.

**The z>2 density seen by the WL signal is from add_shells; the z>2 density in κ_CMB is from the coshirex ladder. These are uncorrelated.**

## Implications for CIB

The user's intuition is correct: for mixed WL × CMB-lensing statistics, preserving the z<2 matter correlation is far more important than the z>2 CIB × κ_CMB correlation.

### For CIB × WL cross-correlation

- Driven by z<2 density (N-body), shared by both WL γ and CIB
- The z>2 CIB is effectively uncorrelated with WL γ regardless of which lognormal set is used, because the WL signal from z>2 is <7% and carried by a lognormal approximation
- **Need**: the N-body density at z<2 (delta_b or the raw particle shells)

### For CIB × κ_CMB cross-correlation

- At z<2: κ_CMB uses native particle shells — correlated with CIB if CIB uses the same N-body density
- At z>2: κ_CMB uses the coshirex ladder — to preserve CIB × κ_CMB correlation, CIB must use the SAME coshirex ladder seeds. Currently ladder_kappa returns only the Born-weighted κ sum; it would need a small modification to also return individual density fields.
- The CIB peak (z~1–3) overlaps only the first few of the 100 ladder shells (z~2–5); the other ~95 shells (z=5→1100) are irrelevant for CIB.

### Recommended approach for NERSC

1. **z<2 (dominant for WL × CIB)**: Transfer delta_b files for a validation subset. For the full campaign, the N-body density is in the raw particle shells on Hypatia — requires either bulk transfer or regeneration from the lightcone data.

2. **z>2 (secondary, for CIB × κ_CMB consistency)**: Modify `coshirex.ladder_kappa` to optionally return individual density maps alongside κ. Use the same seed `stable_seed(sim_id, 'kappa_cmb')`. Apply CIB emissivity kernel j_ν(z) to only the first few shells (z~2–5).

3. **Alternative for z>2**: regenerate the add_shells density with seed `stable_seed(sim_id, 'lognormal shells')`. This gives the density seen by the WL signal, but it is **uncorrelated with κ_CMB** at z>2.

## Reproducibility

Both sets are exactly reproducible given:

1. **Seed**: `stable_seed(sim_id, purpose_string)` — SHA-256 hash, no external state
2. **Cosmological parameters**: per-simulation `control.par`
3. **Shell geometry**: z_values.txt (add_shells) or uniform-in-a grid (coshirex)
4. **Code version**: `mocks_done.json` records the code hash
5. **Library versions**: GLASS, CAMB, NumPy RNG

## Key file paths on Hypatia

- `LSS_forward_model/maps.py` — add_shells (line 25), compute_lensing_fields (line 931), baryonify_density_shells (line 1343), make_kappa_cmb (line 1554)
- `LSS_forward_model/coshirex.py` — ladder_kappa (line 213)
- `Projects/des_decade_run/make_mocks.py` — stable_seed (line 104), model selection (line 707)
- Shell geometry: `mocks/runsW/run001/z_values.txt` (shared by all sims)
- Kappa metadata: `mocks/runsW/run001/kappa_cmb_2048_meta.json`
- delta_b: `mocks/runsW/run001/delta_b_1024_{0,1}.npy` (~4.7 GB each)
