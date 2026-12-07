---
name: CoshiREX ladder benchmark for CIB generation
tags: [investigation, benchmark]
outcome: |-
    Regenerating the ladder density at NSIDE 2048 costs ~2–4 min per simulation (58 shells to z=6). Seeds are stable under early stopping. CIB projections can accumulate during generation at negligible extra cost — no need to save individual shells. For multi-parameter exploration, 3–5 redshift-weighted basis maps (150 MB each at NSIDE 1024) cover the SED parameter space without regeneration.
created-at: 2026-12-07
updated-at: 2026-12-07T10:31:43.650102631Z
id: 01M980YDQTCCZKK2PD8B60EF88
---

Detailed investigation of the coshirex ladder implementation for CIB foreground generation, following [[cib-density-shells]].

## Ladder shell geometry

`coshirex.ladder_windows(z_start=1.987, z_end=1100, num=100)` creates 100 top-hat shells uniform in scale factor (da = −0.00334).

| Range          | Shells | z boundaries |
|----------------|--------|--------------|
| z = 2 → 6     | 58     | Δz ≈ 0.03–0.19 |
| z = 2 → 8     | 67     | Δz ≈ 0.03–0.25 |
| z = 2 → 10    | 74     | Δz ≈ 0.03–0.34 |
| z = 2 → 1100  | 100    | Δz ≈ 0.03–358 |

CIB emission peaks at z ~ 1–3 with a tail to z ~ 5–6. The first 58 shells (z < 6) cover the entire CIB-relevant range. For safety, 67 shells (z < 8) captures any far-tail contribution.

First few shells: z=[1.987, 2.017], [2.017, 2.048], [2.048, 2.079], ..., each ~Δz = 0.03 (fine enough for CIB SED integration).

## Seed stability under early stopping

`np.random.SeedSequence(seed).spawn(N)` creates children with index-based entropy independent of N. Shell k gets the same seed whether we generate 58, 67 or 100 shells. **Early stopping preserves exact reproducibility.**

Verified: `spawn(101)[k].entropy == spawn(60)[k].entropy` for all k < 60.

The seed for each simulation is `stable_seed(sim_id, 'kappa_cmb')`, which is a SHA-256 hash of `"sim_id|kappa_cmb"`. No external state.

## Computational cost breakdown

Production `kappa_cmb` total: ~1400s, dominated by reading 76 native particle shells from Lustre at NSIDE 2048. The ladder part is a small fraction.

**Ladder-only cost estimates** (NSIDE 2048, lmax=4096, l_exact=0):

| Component | Cost | Notes |
|-----------|------|-------|
| CAMB power interpolator | ~5–10s | One `get_matter_power_interpolator` call per simulation |
| Limber shell spectra | ~5s | 16-point Gauss quadrature per shell, vectorised over ell |
| Gaussian spectra solve | ~3–5s | `solve_gaussian_spectra` per shell (pool) |
| Per-shell SHT synthesis | ~1–2s | `ducc0.sht.synthesis` at NSIDE 2048, 8 threads |
| Per-shell lognormal transform | ~0.05s | exp(g − var/2) − 1 |
| **Total (58 shells, z<6)** | **~100–170s** | ~2–3 min |
| **Total (67 shells, z<8)** | **~110–190s** | ~2–3 min |
| **Total (100 shells, all)** | **~160–270s** | ~3–4.5 min |

At NSIDE 1024 (lmax=2048), the per-shell SHT drops to ~0.3s → total ~30–50s for 58 shells.

Production timing reference: `baryons_done.json` records `kappa_cmb: ~1400s` for the full pipeline (native shells + baryon correction + ladder). The ladder is estimated at ~15–20% of this.

## Reuse of existing intermediates

**No intermediates are cached from production.** The Limber spectra, Gaussian spectra and density fields are computed inside `ladder_kappa` and discarded after the Born-weighted sum. Only `kappa_cmb_2048_{dmo,b0,b1}.npy` and `kappa_cmb_2048_meta.json` are saved.

**Within one simulation**, the spectra (Limber + Gaussian) depend only on the cosmology and shell geometry — they are independent of the Born/CIB weights. They must be recomputed per simulation (each has different CAMB parameters) but are shared across all CIB parameter sets for that simulation.

**Across simulations**: no reuse possible (different cosmologies in the Latin hypercube).

## CIB projection during generation

The critical observation: in `_kappa_part`, each shell's density δ_k is generated then immediately accumulated as `kappa += q_born[k] * δ_k`. To add CIB projections, replace the single accumulation with:

```python
kappa += q_born[k] * shift * delta_k
for freq in frequencies:
    cib[freq] += j_nu(z_k, freq) * dchi_k * shift * delta_k
```

**Cost per extra frequency**: one scalar multiply-accumulate per pixel per shell = O(npix) ≈ 50M operations at NSIDE 2048. This is ~0.05s per shell per frequency — **negligible** compared to the ~1.5s SHT. Adding 6 frequency bands adds ~3s to the total 100–170s.

The density generation (SHT + lognormal) is the fixed cost; the number of CIB projections is essentially free.

## Strategies for multi-parameter exploration

### A. Regenerate on demand

Generate shells, accumulate CIB maps with desired weights, discard density. 

- Cost: ~2–3 min per simulation per parameter set (at NSIDE 2048)
- For 829 LCDM sims × K parameter sets: ~K × 40 node-hours
- Best when K ≤ 5–10

### B. Save relevant shells

Save individual density maps to disk, re-weight offline.

| Config | Storage per sim | Storage × 829 sims |
|--------|----------------|---------------------|
| 58 shells, NSIDE 1024, f32 | 2.9 GB | 2.4 TB |
| 58 shells, NSIDE 2048, f32 | 11.7 GB | 9.7 TB |
| 67 shells, NSIDE 1024, f32 | 3.4 GB | 2.8 TB |

- Generation: 2–3 min per sim (once)
- Re-weighting: ~30s per sim per parameter set (read + multiply-accumulate, I/O bound)
- Best when K > 10 and disk is available

### C. Basis maps (recommended for SED exploration)

Accumulate a small number of redshift-weighted basis projections during generation:

```
basis[k] = sum_i phi_k(z_i) * delta_i * dchi_i
```

where {phi_k} is a polynomial or spline basis spanning the CIB emissivity SED space. Any j_nu(z) ≈ sum_k alpha_k(nu, params) * phi_k(z), so CIB_nu ≈ sum_k alpha_k * basis[k].

- 3–5 basis functions (e.g., Chebyshev polynomials on [2, 6]) cover smooth SED variations
- Storage: 3–5 × 50 MB = 150–250 MB per sim at NSIDE 1024; 3–5 × 200 MB at NSIDE 2048
- For 829 sims: 125–210 GB (NSIDE 1024) or 500–830 GB (NSIDE 2048)
- Offline CIB map: matrix multiply coefficients × basis maps (~0.5s per sim per parameter set)
- Best for large parameter grids; validate decomposition error against a few exact regenerations

### D. Hybrid

Generate basis maps for all sims (Strategy C), then regenerate exactly (Strategy A) for the final parameter set(s) to verify.

## Implementation notes

1. **Stopping early**: do NOT change `num` — `ladder_windows` distributes shells uniformly in scale factor, so changing `num` changes ALL boundaries. Instead, build windows with `num=100` (production geometry), then process only the first K. The Limber spectra are per-shell, seeds are index-stable (`SeedSequence.spawn(101)[k]` is independent of the total), and l_exact=0 means no cross-shell conditioning. So shells 0..K−1 from a truncated run are bit-identical to the production's first K shells.

2. **Returning density**: modify `_kappa_part` to return a list of (delta_k, z_k, seed_k) alongside the kappa accumulation, or to accept a list of weight vectors and return one accumulation per vector.

3. **Code version pinning**: production used `git: 04274c1d35ae56f6e12ff527742a052de722309f`. Pin GLASS (67a0af1bd), CAMB, NumPy for exact reproducibility. The lognormal transform depends on the RNG stream (NumPy's PCG64 default_rng is portable across platforms for the same seed).

4. **Memory**: at NSIDE 2048, each density map is ~200 MB (f32) or ~400 MB (f64). With 8 processes (default nproc on 256-thread node), peak memory per process is ~1.5 GB (the alm + map + intermediate). Total: ~12 GB for the ladder workers.
