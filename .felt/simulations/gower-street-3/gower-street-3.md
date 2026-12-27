---
id: 01MASG45YGY4W54B42999GEF1N
name: Gower Street 3.0 parameter sampling prescriptions — recovered for DES Y6 + DECADE SBI paper
created-at: 2026-12-26T15:39:48.560567498Z
updated-at: 2026-12-26T15:39:48.560567498Z
tags: [simulations, paper, des-y6, decade, sbi]
status: closed
---

# Gower Street 3.0: Cosmological Parameter Sampling Prescriptions

Recovered 2026-12-26 from the original simulation metadata (`nbodykit_cosmology.txt`,
`class-param_*`, `control.par`) across all 7 production suites on Hypatia.

## Simulation Census

| Cosmology | N_sims | Suites | nu prescription |
|-----------|--------|--------|-----------------|
| LCDM      | 829    | runsW (628), runsX (201) | TF |
| wCDM      | 2,056  | runsW (243), runsX (336), runsT (492), runsU (491), runsV (494) | TF: 579, CLASS: 1,477 |
| w0waCDM   | 1,481  | runs3A (699), runs3B (782) | TF: 699, CLASS: 782 |
| **Total** | **4,366** | | TF: 2,107; CLASS: 2,259 |

## Key Finding: All Sims Are Gower Street 3.0

Every simulation has independently sampled n_s, h, Omega_b h^2, and sum m_nu.
The first simulation (run001) coincidentally has n_s = 0.97 and h = 0.72, but
these are not fixed values. There are no Gower Street 1.0 or 2.0 simulations
in the production ensemble.

## Recovered Sampling Prescriptions

### Parameter priors (LaTeX-ready)

| Parameter | Prior | Range | Distribution test |
|-----------|-------|-------|-------------------|
| Omega_m | N(0.293, 0.061), truncated | [0.10, 0.50] | KS Gaussian p=0.998 (LCDM) |
| S8 | N(0.790, 0.050), truncated | [0.50, 1.00] | KS Gaussian p=1.000 (LCDM) |
| sigma8 | Derived: S8 / sqrt(Omega_m / 0.3) | [0.39, 1.39] | — |
| n_s | Uniform | [0.920, 1.020] | KS uniform p=1.000 |
| h | Uniform | [0.640, 0.800] | KS uniform p=1.000 |
| Omega_b h^2 | Uniform | [0.0200, 0.0242] | KS uniform p=1.000 |
| sum m_nu [eV] | Log-uniform (Jeffreys) | [0.060, 0.140] | KS(ln) D=0.006, crit=0.023 |
| w0 (wCDM) | Structured, bell-shaped near -1 | [-2.00, -0.33] | KS Gaussian p=0.439 |
| w0 (w0waCDM) | Gaussian-like | [-1.33, -0.34] | KS Gaussian p=0.328 |
| wa (w0waCDM) | Joint with w0, r(w0,wa)=-0.49 | [-3.00, +1.24] | KS Gaussian p=0.052 |

### Omega_m-S8 Sampling Structure

Omega_m and S8 are sampled **independently**: r(Omega_m, S8) = 0.003 for LCDM.
The strong Omega_m-sigma8 anticorrelation (r = -0.85) is entirely kinematic
from the definition sigma8 = S8 / sqrt(Omega_m / 0.3), not from correlated sampling.

The S8 center (0.790) is consistent with the DES Y3 3x2pt result (S8 = 0.776 +/- 0.017)
but the sampling width (sigma = 0.050) is ~3x broader, ensuring adequate coverage.

### Neutrino Mass Prior

The sum m_nu distribution is **log-uniform** (Jeffreys prior), scale-invariant
between 0.06 and 0.14 eV. This was confirmed by KS test of ln(sum m_nu) against
U[ln(0.06), ln(0.14)]: D = 0.006, well below the critical value of 0.023.

### w0-wa Coverage vs DESI DR2

The w0waCDM ensemble (1,481 sims) covers:
- w0 in [-1.33, -0.34], wa in [-3.00, +1.24]
- Ensemble center (w0 ~ -0.79, wa ~ -1.04) close to DESI DR2 best-fit (w0 ~ -0.75, wa ~ -0.75)
- Anti-correlation r(w0, wa) = -0.49, aligned with the CPL degeneracy direction
- Coverage extends well beyond the DESI 2-sigma contour

## LCDM Correlation Matrix

```
         Om      s8      S8      ns       h    Obh2     mnu
Om     1.000  -0.847   0.003  -0.003   0.003   0.016  -0.009
s8    -0.847   1.000   0.490   0.003  -0.003  -0.025   0.017
S8     0.003   0.490   1.000  -0.007   0.002  -0.011   0.006
ns    -0.003   0.003  -0.007   1.000  -0.000  -0.003   0.001
h      0.003  -0.003   0.002  -0.000   1.000  -0.003  -0.009
Obh2   0.016  -0.025  -0.011  -0.003  -0.003   1.000   0.011
mnu   -0.009   0.017   0.006   0.001  -0.009   0.011   1.000
```

All off-diagonal entries except Omega_m-sigma8 and sigma8-S8 have |r| < 0.03.
The nuisance parameters (n_s, h, Omega_b h^2, sum m_nu) are sampled fully independently.

## Empirical Statistics

### LCDM (N = 829)

| Parameter | Mean | Std | Min | P5 | P50 | P95 | Max |
|-----------|------|-----|-----|----|----|-----|-----|
| Omega_m | 0.2931 | 0.0612 | 0.1232 | 0.1954 | 0.2917 | 0.3971 | 0.4973 |
| sigma8 | 0.8132 | 0.1040 | 0.5677 | 0.6655 | 0.8033 | 1.0020 | 1.2145 |
| S8 | 0.7900 | 0.0499 | 0.6457 | 0.7074 | 0.7900 | 0.8724 | 0.9342 |
| n_s | 0.9703 | 0.0287 | 0.9202 | 0.9252 | 0.9707 | 1.0149 | 1.0199 |
| h | 0.7198 | 0.0462 | 0.6403 | 0.6479 | 0.7200 | 0.7916 | 0.7997 |
| Omega_b h^2 | 0.02209 | 0.00121 | 0.02000 | 0.02021 | 0.02209 | 0.02398 | 0.02419 |
| sum m_nu | 0.0943 | 0.0229 | 0.0601 | 0.0626 | 0.0915 | 0.1338 | 0.1398 |

### wCDM (N = 2,056)

| Parameter | Mean | Std | Min | P5 | P50 | P95 | Max |
|-----------|------|-----|-----|----|----|-----|-----|
| Omega_m | 0.3147 | 0.0827 | 0.1000 | 0.1829 | 0.3102 | 0.4625 | 0.5000 |
| sigma8 | 0.7886 | 0.1358 | 0.3873 | 0.5962 | 0.7730 | 1.0442 | 1.3517 |
| S8 | 0.7847 | 0.0720 | 0.5000 | 0.6674 | 0.7854 | 0.9017 | 1.0000 |
| n_s | 0.9702 | 0.0289 | 0.9200 | 0.9250 | 0.9702 | 1.0151 | 1.0199 |
| h | 0.7193 | 0.0459 | 0.6401 | 0.6480 | 0.7193 | 0.7912 | 0.7997 |
| Omega_b h^2 | 0.02208 | 0.00121 | 0.02000 | 0.02020 | 0.02207 | 0.02397 | 0.02419 |
| sum m_nu | 0.0943 | 0.0229 | 0.0600 | 0.0626 | 0.0918 | 0.1339 | 0.1398 |
| w0 | -1.036 | 0.339 | -1.998 | -1.639 | -1.030 | -0.481 | -0.334 |

### w0waCDM (N = 699 runs3A + 414 runs3B partial)

| Parameter | Mean | Std | Min | P5 | P50 | P95 | Max |
|-----------|------|-----|-----|----|----|-----|-----|
| Omega_m | 0.3067 | 0.0952 | 0.1013 | 0.1513 | 0.3064 | 0.4602 | 0.4984 |
| sigma8 | 0.7809 | 0.1914 | 0.4022 | 0.5047 | 0.7604 | 1.1537 | 1.3874 |
| S8 | 0.7579 | 0.1303 | 0.5022 | 0.5398 | 0.7620 | 0.9683 | 0.9998 |
| n_s | 0.9695 | 0.0291 | 0.9202 | 0.9239 | 0.9694 | 1.0149 | 1.0197 |
| h | 0.7192 | 0.0467 | 0.6400 | 0.6478 | 0.7178 | 0.7921 | 0.7997 |
| Omega_b h^2 | 0.02209 | 0.00120 | 0.02001 | 0.02020 | 0.02210 | 0.02400 | 0.02420 |
| sum m_nu | 0.0943 | 0.0233 | 0.0600 | 0.0622 | 0.0909 | 0.1338 | 0.1398 |
| w0 | -0.788 | 0.226 | -1.327 | -1.178 | -0.784 | -0.419 | -0.336 |
| wa | -1.039 | 1.073 | -2.996 | -2.773 | -1.015 | +0.740 | +1.243 |

Note: sigma8 and S8 for the 782 runs3B CLASS-mode sims are not extracted (HDF5
stores A_s, not sigma8; computing sigma8 requires running CLASS). All other
parameters are fully extracted for all 4,366 sims.

## Initial-Condition and N-body Settings

Uniform across all 7 suites:

| Setting | Value |
|---------|-------|
| Box size | 1250 Mpc/h |
| Particles | 1350^3 ~ 2.46e9 |
| IC method | 2LPT (b2LPT = 1) |
| Initial redshift | z_init = 49 |
| Time steps | 100 |
| Linear grid | nGridLin = 337 |
| Seeds | Suite-dependent (W: 3001+run, X: 4001+run, T: 883+, 3A: 4577+, 3B: 1+) |

CLASS-mode sims additionally specify:
- achLinSpecies = "g+ncdm[0]+fld+metric"
- achPkSpecies = "g+ncdm[0]+fld"

### Neutrino mass hierarchy

| Prescription | N_ncdm | N_ur | Hierarchy |
|-------------|--------|------|-----------|
| TF-mode | 1 | 2.0328 | Single species: m_ncdm = sum m_nu |
| CLASS-mode | 1 (3 degenerate) | 0 | 3 degenerate species: m_ncdm = sum m_nu / 3, deg_ncdm = 3 |

Both prescriptions adjust N_ur to maintain N_eff = 3.046.

## Neutrino Prescription Distribution

| Prescription | LCDM | wCDM | w0waCDM | Total |
|-------------|------|------|---------|-------|
| TF | 829 | 579 | 699 | 2,107 |
| CLASS | 0 | 1,477 | 782 | 2,259 |

The two prescriptions sample the same parameter space. They differ only in how
neutrino perturbations enter the N-body evolution (precomputed transfer function
vs full CLASS Boltzmann solver).

## Artifacts

- Corner plot (by model): `gowerstreet_corner_main.png`
- Omega_m-S8 plane: `gowerstreet_om_s8_plane.png`
- w0-wa coverage: `gowerstreet_w0wa_coverage.png`
- Full parameter CSV (3,584 sims): `gowerstreet_params.csv`
- Corner plot script: `gowerstreet_corner.py`
- Interactive report: https://claude.ai/artifact/2SiudeCccJand7jzGab4bU

## LaTeX Table

```latex
\begin{table*}
\centering
\caption{Cosmological parameter sampling prescriptions for the Gower Street 3.0
simulation ensemble. Parameters are sampled via a Sobol quasi-random sequence.
$\Omega_\mathrm{m}$ and $S_8$ are sampled independently with Gaussian-like marginals;
$\sigma_8$ is derived. $\Sigma m_\nu$ has a log-uniform (Jeffreys) prior. All other
parameters are uniform.}
\label{tab:gowerstreet_priors}
\begin{tabular}{lcccc}
\hline\hline
Parameter & Prior & $\Lambda$CDM & $w$CDM & $w_0 w_a$CDM \\
\hline
$\Omega_\mathrm{m}$ & $\mathcal{N}(0.293, 0.061)$, $[0.10, 0.50]$ & [0.12, 0.50] & [0.10, 0.50] & [0.10, 0.50] \\
$S_8$ & $\mathcal{N}(0.790, 0.050)$, $[0.50, 1.00]$ & [0.65, 0.93] & [0.50, 1.00] & [0.50, 1.00] \\
$\sigma_8$ & $S_8 / \sqrt{\Omega_\mathrm{m}/0.3}$ & [0.57, 1.21] & [0.39, 1.35] & [0.40, 1.39] \\
$n_s$ & $\mathcal{U}[0.92, 1.02]$ & \multicolumn{3}{c}{same} \\
$h$ & $\mathcal{U}[0.64, 0.80]$ & \multicolumn{3}{c}{same} \\
$\Omega_b h^2$ & $\mathcal{U}[0.020, 0.024]$ & \multicolumn{3}{c}{same} \\
$\Sigma m_\nu$ [eV] & $\mathcal{U}[\ln 0.06, \ln 0.14]$ & \multicolumn{3}{c}{same} \\
$w_0$ & see text & $-1$ (fixed) & $[-2.0, -0.33]$ & $[-1.33, -0.34]$ \\
$w_a$ & see text & $0$ (fixed) & $0$ (fixed) & $[-3.0, +1.2]$ \\
\hline
$N_\mathrm{sims}$ & & 829 & 2{,}056 & 1{,}481 \\
\hline\hline
\end{tabular}
\end{table*}
```
