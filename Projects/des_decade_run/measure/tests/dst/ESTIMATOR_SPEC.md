# Directional spherical scattering estimator for DES–DECADE (specification, 2026-12-07)

Status: approved by the user 2026-12-07 with parity averaging; implemented in `LSS_forward_model/summary_statistics_gpu.py` (part 1; developed as directional_st.py)
(validation `validate_dst.py`, benchmark `bench_dst.py`). Sections 7–9 record the adopted configuration.
Counts are exact orbit enumerations (`estimator_counts.py` in this directory).

## 0. Notation

- Fields: κ^a, a = 1..4, the production E-mode convergence (per-bin mean shear removed, ℓ 50–2000),
  each zero outside its own bin mask.
- Averages ⟨X⟩ = Σ_p w_p X_p / Σ_p w_p over one common analysis mask (default: intersection of the four
  bin masks, 1,459,015 NSIDE-1024 pixels = 99.1 % of the union), quadrature weights w_p of the per-scale
  CAR geometry. Cov(X, Y) = ⟨XY⟩ − ⟨X⟩⟨Y⟩.
- Wavelets: s2wav directional wavelets of Megan's library (λ = 2, N = 3). Scales j = 1..n_j
  (larger j = finer); orientations g ∈ Z₅, γ_g = 2πg/5. W is real and π-periodic in γ, so the five
  γ_g are five distinct directions spaced π/5 on [0, π). A rotation of the local frame by 2π/5 maps
  g → g+1 exactly (steerable, azimuthal orders m = 0, ±2); parity maps g → −g.
- First layer (computed **once per bin**): W^a_{j,g} = Ψ_{j,g} ⋆ κ^a, U^a_{j,g} = |W^a_{j,g}|.
- Second layer (once per bin): V^a_{j1,g1; j2,g2} = Ψ_{j1,g1} ⋆ U^a_{j2,g2}, j1 < j2.
- Orientation average (applied after the nonlinear products, keeps relative orientations δ):
  T̄(δ_2,…,δ_k) = (1/5) Σ_g T(g, g+δ_2, …, g+δ_k). A statistic with k orientation slots has 5^(k−1) classes.
  This is not equivalent to isotropic filtering: the products are formed at fixed orientations first.
- Parity is retained (δ and −δ kept separate). Ordered bin pairs (a, b): 16; unordered: 10.

## 1. Statistics

| # | Name | Definition | Pairs | Index set | Per pair (general) | n_j = 6 |
|---|------|------------|-------|-----------|--------------------|---------|
| 1 | P00 | (1/5)Σ_g ⟨W^a_{j,g} W^b_{j,g}⟩ | 10 unordered (P00^{ab} = P00^{ba}) | j | n_j | 6 → **60** |
| 2 | S1 | (1/5)Σ_g ⟨U^a_{j,g}⟩ | 4 bins | j | n_j | 6 → **24** |
| 3 | D01 (direct phase–modulus) | (1/5)Σ_g Cov(W^a_{j,g}, U^b_{j′,g+δ}) | 16 ordered | j ≤ j′ (modulus at equal or finer scale), δ ∈ Z₅ | 5·n_j(n_j+1)/2 | 105 → **1680** |
| 4 | D11 (direct modulus–modulus) | (1/5)Σ_g Cov(U^a_{j,g}, U^b_{j′,g+δ}) | 4 auto + 6 unordered cross | all (j, j′), δ | auto 2n_j + 5·n_j(n_j−1)/2; cross 5·n_j² | 87 / 180 → **1428** |
| 5 | C01 (Megan) | (4π/norm)(1/5)Σ_g ⟨W^a_{j1,g} V^b_{j1,g; j2,g+δ}⟩ | 16 ordered | j1 < j2, δ | 5·n_j(n_j−1)/2 | 75 → **1200** |
| 6 | C11 (Megan) | (4π/norm)(1/5)Σ_g ⟨V^a_{j1,g; j2,g+δ2} V^b_{j1,g; j2′,g+δ2′}⟩ | 4 auto + 6 unordered cross | j1 < j2, j2′; δ2, δ2′ | auto 25·C(n_j,3) + 15·C(n_j,2); cross 25·Σ_{k<n_j} k² | 725 / 1375 → **11150** |

**Total, n_j = 6: 15,542** (P00 60, S1 24, D01 1680, D11 1428, C01 1200, C11 11150; C11 is 72 %).
n_j = 5: 9,160 (50, 20, 1200, 990, 800, 6100).
For later reference only, additionally averaging parity: n_j = 6 → 8,558; n_j = 5 → 5,100.

Pair bookkeeping (exact identities only, used to remove duplicates):
- P00^{ab}_j = P00^{ba}_j.
- D11^{ab}(j, j′, δ) = D11^{ba}(j′, j, −δ): one unordered cross pair with all ordered (j, j′) covers both
  orders. Within an auto pair this becomes an exchange symmetry. No such symmetry is assumed inside a
  cross pair (D11^{ab}(j, j, δ) ≠ D11^{ab}(j, j, −δ) in general).
- C11^{ab}(j1; j2, δ2; j2′, δ2′) = C11^{ba}(j1; j2′, δ2′; j2, δ2): same treatment.
- D01 and C01 have no exchange identity: (a, b) and (b, a) are both kept, all 16 ordered pairs.
- Auto D11 at (j, j, δ = 0) is dropped: its raw moment ⟨U²⟩ = ⟨W²⟩ is P00^{aa}_j exactly (W is real), so
  the covariance only adds the orientation scatter of S1. For a ≠ b it is kept (⟨|W^a||W^b|⟩ ≠ ⟨W^a W^b⟩).

Mean subtraction: D01 and D11 are covariances (both legs' masked means subtracted), as in pywph;
for D11 this is an invertible reparametrisation given S1 per orientation. C01 and C11 keep Megan's raw
normalisation (the band-pass Ψ_{j1} already removes the mean of the modulus up to mask edges).

## 2. Historical WPH, verified (pywph 1.0.1, `Projects/RR2/run_measurements_DES_DECADE.py:273-354`)

`WPHOp(256, 256, J=7, L=3, j_min=0, dn=0)`, `cross=True` on tiles of bin a (data1) and bin b (data2),
`norm=None` (both legs mean-subtracted, no std division), `to_isopar()`, real part. Bump steerable,
complex (analytic) wavelets; t = 0..2 orientations on [0, π).
- S01^{ab}(j) = Re⟨(|x^a⋆ψ_{j,t}| − mean)(x^b⋆ψ_{j,t} − mean)*⟩, same scale, same orientation, j = 0..6: **7**.
- C01^{ab}(j1, j2, dt) = Re⟨(|x^a⋆ψ_{j1,t1}| − mean)(x^b⋆ψ_{j2,t2} − mean)*⟩ with j1 < j2 (modulus at
  the **finer** scale, wavelet at the coarser), all 21 scale pairs (dj default), t2 ∈ {t1−1, t1}
  (dl = L//2 = 1), no translations (dn = 0): **63** = 21 × 3 isopar classes dt ∈ {0, 1, 2}.
  dt = 1 and dt = 2 are the same physical relative angle (−π/3 mod π; dt = 2 is the t1 = 0 case where
  t2 wraps to the conjugate wavelet), so they are equal in expectation: 2 physical classes, 3 stored.
- 70 per ordered pair × 16 = 1120. Bin a always enters through the modulus, bin b linearly. No S00, C00,
  S11 kept; no modulus–modulus term.
- Mapping: WPH S01 ↔ D01(j, j, δ = 0); WPH C01 ↔ D01(j < j′, δ). Proposed D01 is a strict superset
  (all five relative orientations, also same-scale δ ≠ 0). Note the bin roles: pywph (a, b) =
  modulus of a × wavelet of b = D01^{ba}; with all 16 ordered pairs the sets coincide.
- Difference: s2wav W is real, so the "phase" is the sign of W; ⟨W|W|⟩ probes the same odd
  (skewness-like) information that the complex WPH S01/C01 carry through the phase.

## 3. Availability in Megan's library (`somapy/harmonic.py`, ScatterTransform._stats, commit 4774821)

| Statistic | In library | Notes |
|-----------|------------|-------|
| P00 cross | yes | `from_alm(alm_a, alm_b)`; per orientation (30), same orientation only |
| S1 | yes | per field |
| C01 cross | yes | first argument linear, second through the modulus; call (a, b) and (b, a) |
| C11 cross | yes | all ordered (j2, j2′); one call per unordered pair |
| D01 direct | **no** | to add (graph ST S3 is the isotropic auto-only version) |
| D11 direct | **no** | to add |
| orientation averaging | **no** | post-processing over the stored γ axes (exact cyclic shift) |
| bin reuse across pairs | **no** | `_stats` recomputes the first and second layers of both fields per call; the runner uses ½(κ_a+κ_b) |

## 4. Not exact redundancies, but expected strong correlations (kept, per request)

- C01 vs D01: on the unmasked sphere ⟨Ψf · ΨM⟩ = ⟨(Ψ†Ψ f) · M⟩, so C01 is D01 with the linear leg
  filtered by Ψ†Ψ (squared radial profile, azimuthal orders up to ±4) instead of Ψ. Mask weights break
  the identity; the two are different but highly correlated.
- C11 vs D11: D11 is the unfiltered modulus covariance; by the s2wav frame identity it equals the sum of
  C11-type terms over **all** j1 (and the scaling function), but C11 only includes j1 coarser than both
  moduli, so there is no exact linear dependence.

## 5. Implementation outline (historical; implemented in summary_statistics_gpu.py part 1, sections 10-12)

1. Per bin: alm → W^a (n_j × 5 maps on per-scale geometries), U^a, V^a (Megan's second layer). 4 first
   layers per realisation instead of 10 (current runner) or 2 × 16 (calling `from_alm` per ordered pair).
2. Contractions only (weighted inner products) for all pairs: P00, S1, C01, C11 from stored W, V; D01 and
   D11 need both legs on one grid: synthesise the coarser band-limited W_j on the finer scale's geometry
   (exact) and take |·| there, so the modulus is never interpolated.
3. Orientation orbit averaging and duplicate removal by fixed index tables (from `estimator_counts.py`).
4. Validate: numpy vs JAX, `from_alm` cross outputs reproduced for P00/C01/C11, orbit tables against a
   brute-force rotated-map test, then GPU memory/time on A100-40/80 GB.

## 6. Defaults that are still choices

- Scales: n_j = 6 at L = 2048 (j = 6..11, ℓ ≈ 36–2047) matches our ℓ ≤ 2000 maps; Megan's L = 3072,
  j = 7..12 puts j = 12 and most of j = 11 above ℓ = 2000.
- Common intersection mask for all pairs (alternative: per-pair intersection; changes nothing in the counts).
- D01 restricted to modulus at equal or finer scale (as WPH; modulus coarser than the linear leg has
  nearly disjoint ℓ support and is not computed by pywph either).
- Same-orientation P00 only (cross-orientation P00 is second order, power-spectrum information).
- Refinement factor for the modulus (×1 or ×4); does not change the counts.

## 7. Adopted configuration (user decision 2026-12-07)

Six scales (lmax 2047, J_min 6, j = 6..11), five orientations (N = 3), all six families, genuine crosses,
D5 averaging (absolute orientation AND parity) after the products; the unaveraged arrays are kept as an
optional diagnostic (`raw`, or `reduce(raw, level='iso' | 'none')`). The auto D11 diagonal is RETAINED
(section 8), so the counts are:

| Family | auto / cross per pair | Total |
|---|---|---|
| P00 | 6 / 6 (10 unordered) | 60 |
| S1 | 6 per bin | 24 |
| D01 | 63 per ordered pair (21 scale pairs x 3 classes of delta: 0, +-1, +-2) | 1008 |
| D11 | 63 auto (21 x 3) / 108 cross (36 x 3) | 900 |
| C01 | 45 per ordered pair (15 x 3) | 720 |
| C11 | 395 auto / 715 cross (13 relative classes; 9 for j2 = j2' in autos) | 5870 |
| **Total** | | **8582** |

Without parity averaging ('iso'): 15,566; unaveraged ('none', exchange duplicates removed): 77,830.

## 8. D11 diagonal after orientation averaging (not redundant)

Per orientation, with the centred definition, D11^{aa}(j, g; j, g) = <W_{j,g}^2> - <|W_{j,g}|>^2 =
P00_{j,g} - S1_{j,g}^2 exactly (verified to 1e-15). After averaging over g:
  mean_g D11 = P00bar_j - mean_g S1_{j,g}^2 = P00bar_j - S1bar_j^2 - var_g(S1_{j,g}).
The first two terms are functions of the retained averaged P00 and S1; the orientation scatter of S1,
var_g(S1_{j,g}), is not. The coefficient is therefore not exactly redundant after averaging; it carries
the across-orientation dispersion of the mean modulus (sample anisotropy, small: var_g/S1bar^2 ~ 3e-4 in
the low-resolution test). It is kept (24 coefficients).

## 9. Real versus complex directional wavelets

Megan's filters (N odd, azimuthal orders 0, +-2) are real and even under a rotation by pi, so W is real.
pywph bump wavelets are complex and (nearly) analytic: support on the half plane k.e_theta > 0, with real
part = an even kernel and imaginary part = its odd quadrature partner.

Implications:
- Linear leg. For a real field and any complex wavelet, rotating by pi conjugates W while |W| is
  unchanged; for a statistically isotropic field the imaginary part of every <|W1| W2> therefore vanishes in
  expectation, and Re W is the even (real) wavelet. The linear leg of D01 is thus equivalent in the two
  cases (pywph keeps only the real part for this reason).
- Modulus leg. Complex: |W| = sqrt(W_e^2 + W_o^2) is the local envelope, phase invariant, with power only
  at low wavenumber. Real: |W_e| = envelope x |cos(phase)| is rectified: it oscillates at the carrier and
  carries power near 2 x the band centre. With lambda = 2 that harmonic lands in the next finer band, so
  real-wavelet D11 (and D01) between adjacent scales contain a rectification contribution already present
  for Gaussian fields, and |W_e| also fluctuates for a perfectly uniform oscillation. D01 is zero in
  expectation for any field symmetric under f -> -f in both cases (|W| even, W odd in f), so it remains a
  purely non-Gaussian statistic. With real W the D11 diagonal raw moment equals P00 (section 8); with
  complex W it equals P00_even + P00_odd.
- Megan's C01/C11 re-filter the modulus at the coarser scale j1, which mostly suppresses the 2x-carrier
  part; the real/complex difference matters most for the direct D01 and D11.

Support. Megan's module rejects even N ("even N gives complex filters; this module supports odd N"): the
s2wav even-N filters (orders +-1, +-3) are purely imaginary, i.e. i x an odd real kernel. Adding them to the
N = 3 filters gives a complex wavelet psi_e + i psi_o. With s2wav's own N = 4 angular profile at unit
relative weight the combination has 1.2 % of its angular energy in the back half-plane (L2-optimal odd
partner with orders 1, 3: 0.4 %; a real wavelet: 50 %), so it is a good quadrature pair. Cost: two extra
spin syntheses (spin 1, 3) per scale and field in the first layer and in the D re-synthesis; the second
layer is unchanged if C01/C11 keep real re-filtering. Orientations stay five on [0, pi) since
W(gamma + pi) = conj W(gamma). Implemented (user request 2026-12-07) with complex filters in both layers:
section 10.

## 10. Complex wavelets as implemented (`wavelet='complex'`, same interface as `'real'`)

Filters. Psi = Psi_e + i Psi_o: Psi_e = Megan's N = 3 filter (orders 0, +-2); Psi_o = s2wav N = 4 angular
profile (orders 1, 3) times the same radial kernel kappa_j, unit relative weight (fixed by the plane-wave
convention test: the odd part enters ducc's beam convention as i b; fitted odd/even scale -1, residual 6e-12;
envelope modulation on a plane wave 3.7-4.0 %). Steering of the odd part on the five directions
gamma_g = 2 pi g / 5: W_o(gamma) = sum_{n=1,3} [2 sin(n gamma) Re f_n + 2 cos(n gamma) Im f_n], (Re f_n, Im f_n) =
(Q, -U) of the spin-n synthesis of (E = -a fl_o, B = 0).  Re(complex W) = real W exactly (checked to 0).

Second layer. U = |W| (envelope) is the input of the second layer, which also uses the complex filters:
V = Psi_{j1,g1} * U_{j2,g2} complex.

Symmetries, verified rather than assumed:
- W(gamma + pi) = conj W(gamma) exactly for a real field (odd part changes sign), U is pi-periodic, V conjugates.
- Every family is <X conj(Y)> (or <X U>) of such maps, so a rotation by pi of all orientation slots maps each raw
  coefficient to its complex conjugate pixel by pixel.  The average over all ten absolute orientations
  (five directions and their pi partners) is therefore exactly Re of the average over g -> g + 1: imaginary parts
  vanish IDENTICALLY after full absolute-orientation averaging, for any field and any mask.  reduce() returns Re
  of the rotation average (optionally parity averaged); reduce_imag() returns the imaginary parts of the
  five-direction averages, which are not zero on one realisation (|Im|/|Re| = 1e-2 to 1e-1, validate_dst.py) but
  zero in expectation for statistically isotropic fields (ensemble test: section 11).
- Conjugation: P00 = <W^a conj W^b>, C01 = <W^a conj V^b>, C11 = <V^a conj V^b>; D01 = Cov(W^a, U^b) (U real),
  D11 = Cov(U^a, U^b) real.
- Exact duplicates (unchanged rules, checked numerically to 5e-16): P00^{ab} = conj P00^{ba};
  D11^{ab}(j,g;j',g') = D11^{ba}(j',g';j,g); C11^{ab}(j2,g2;j2',g2') = conj C11^{ba}(j2',g2';j2,g2).  After Re
  these are plain exchange duplicates, so the same orbit tables give the same counts as for real wavelets:
  8582 coefficients (iso_parity), 15566 (iso), 77830 (none).  D01, C01: all 16 ordered bin pairs.
- D11 diagonal raw moment <U^2> = Re P00 (= P00_even + P00_odd for complex W): identity checked to 5e-15; the
  orientation-averaged diagonal is still not redundant (section 8).
- Sign symmetry f -> -f: W -> -W, U -> U, V -> V, so D01 and C01 are odd and vanish in expectation for any
  sign-symmetric field (Gaussian), for real and complex wavelets alike (rectification by a real wavelet does not
  create a Gaussian phase-modulus expectation).  Ensemble test: section 11.

## 11. Validation (2026-12-07)

- Real option = somapy `from_alm(alm_a, alm_b)` (P00, S1, C01, C11, all 16 ordered pairs): <= 1e-14, numpy and JAX,
  refine 1 and 4 (`validate_dst.py small`).
- Batched/staged implementation = per-map reference implementation (`_raw_unbatched`): <= 4e-15.
- Independent calculation (`independent_check.py`, ducc0.totalconvolve, masked sky, no shared code): all six
  families <= 6e-12 relative, real and complex.
- Identities: D11 diagonal + S1^2 = Re P00 (5e-15); (conjugate) exchange P00, D11, C11 (<= 6e-16);
  Re(complex W) = real W (0).
- Ensembles (`ensemble_dst.py`, `analyse_ensemble.py`; 100 realisations each, DES Y6 4-bin intersection mask,
  lmax 2047, J_min 6, iso_parity; outputs `/pscratch/sd/m/mgatti/st_bench/ensemble/`, summary `analysis.json`):
  * Gaussian correlated tomographic fields (`hp.synalm` with the mean auto/cross spectra of 20 mocks): D01 and C01
    vanish: z = mean/(std/sqrt N) per coefficient is N(0,1) (std 1.03-1.05, chi2/dof 1.06-1.11, 0-0.2% |z| > 3,
    max |z| 3.5), for complex and real, refine 1 and 4. All imaginary parts (P00, D01, C01, C11 before parity
    merging) vanish (chi2/dof 1.01-1.03). P00, S1, D11, C11 are detected at |z| up to 8e3 (control).
  * Gower St mocks (rotation 0, Gower baryonified DES Y6 files, KS iter 3, uniform mean subtraction; the ensemble
    includes the cosmology variation of the suite): D01 and C01 detected (28-29% of the coefficients |z| > 3, max 21),
    so they carry non-Gaussian information. D01/C01 imaginary parts are consistent with zero (chi2/dof 1.04-1.05);
    the C11 imaginary parts show a mild excess (chi2/dof 1.6, 2.1% |z| > 3, max 6.2), absent for Gaussian fields with
    the same mask, broad in bins and orientations and largest at the largest j1: a parity-odd response of the
    non-Gaussian, spatially inhomogeneous mocks (fixed footprint and galaxy counts) — not in the data vector, which
    keeps the parity-merged real parts.
  * Refine 4 vs 1 (in units of the across-simulation scatter sigma of refine 1): P00, S1, D01, D11 identical (the
    refinement only enters the second layer). C01: max shift 0.12 sigma (complex), 0.33 sigma (real). C11: 99% of the
    coefficients within 0.045 sigma (complex) / 0.91 sigma (real); a few coefficients at the finest scale pair
    (j1, j2) = (10, 11), auto-pairs of bins 1-3, shift by up to 9.6 sigma (complex; 20 of 5870 above 1 sigma) and
    44 sigma (real; 60 above 1 sigma): aliasing of the modulus on the native grid, 4x smaller for the complex
    (nearly analytic, smoother envelope) wavelets. The shifts are deterministic (difference scatter <= 0.5 sigma,
    correlation 1.000) and identical for simulations and data, so refine 1 is a consistent definition; refine 4 costs
    +45% GPU time.
  * Full sphere vs row cut (cut = False on 80 GB A100s): P00, S1, D01, D11 identical (<= 1e-12 sigma); C01 max
    0.005 sigma; C11 median 0.014 sigma, 99% 0.41 sigma, max 0.88 sigma (the second-layer convolution of |W| near the
    first and last mask rows), difference scatter <= 0.05 sigma, correlation 1.0000: the row cut is a sub-sigma
    deterministic redefinition, applied identically to simulations and data.
  * Complex vs real (matched labels): different statistics (shifts up to 140 sigma in C11, 78 sigma in S1) whose
    matched coefficients are correlated at >= 0.99 across realisations (median 0.999).
  * Found and fixed during the ensembles: 9 of the first 100 historical mock files (9, 27, 29, 33, 51, 76, 86, 90, 96) carry non-finite shear values in
    stored pixels; production (`measure_mocks.Fields.prepare`) rejects them, `ensemble_dst.py` now zeroes and
    unmasks them as the historical pipeline did. The first Gaussian ensembles (spectra averaged over files with
    NaN) were discarded (`/pscratch/sd/m/mgatti/st_bench/ensemble_invalid_nan/`).

## 12. GPU implementation and performance (2026-12-07)

- All fields, all azimuthal orders (spins [0, 2], complex [0, 2, 1, 3]) and, in the second layer, all j2 > j1 and
  all g2 of a scale go through ONE ducc synthesis; the moduli of all fields and directions through one analysis.
- JAX evaluation in small jitted blocks (first layer; P00/S1; D per (grid, field); moduli per scale; C per j1 with
  the complex second layer steered one direction at a time), dispatched from Python; the coefficient arrays are
  assembled on the host.  A single jit of the whole estimator kept all intermediates in one XLA arena (> 14 GiB for
  complex) and serialised ~600-1200 FFI calls: 5-48 s per realisation depending on the node.
- Steady time per 4-bin realisation, A100-SXM4-40GB, row cut (12 calls, job 62826159): real 0.84 s,
  complex 2.06 s, complex refine 4 3.13 s; scatter +-0.5 %; JAX peak 8.4 (real) / 15.4 GiB (complex).
  First call (XLA compilation) 15-37 s, once per process; estimator construction 6-8 s.
- HEALPix SHTs on the GPU (ducc CUDA, HEALPix rings): exact but 14.5 s per NSIDE-1024 map2alm: rejected; mass maps
  stay on the CPU (production functions) and run in prefetch worker processes.
- Production driver (`measure_gpu.py`), sustained, A100-SXM4-40GB, 16 tasks x 4 sets of run050 per variant, four
  variants on one node (2026-12-07, `/pscratch/sd/m/mgatti/st_bench/sustained/`): per set median [16-84%]
  complex 2.24 [1.95-2.58] s, complex refine 4 3.26 [2.73-3.87] s, real 1.04 [0.93-1.18] s, real refine 4 1.59 s;
  11-13 s per 4-set task including preparation (two CPU prefetch workers, harmonic-space mass maps); nvidia-smi
  peak 29.9 GB (complex), 31.3 GB (complex refine 4), 15.7 GB (real). Requires `XLA_PYTHON_CLIENT_ALLOCATOR=
  cuda_async`: with XLA's BFC pool, ducc's cudaMallocAsync scratch and the BFC pool each kept freed memory across the
  four set geometries and complex refine 4 ran out of memory (40.4 GB).

## 13. Production configuration: refine and row-padding convergence (2026-12-08, frozen)

Production (user decision 2026-12-08): **complex wavelets, refine 4, row cut widened by 8 degrees (`pad=8`)**, all six
families, 8582 coefficients; real wavelets, refine 1/8, other paddings and the full sphere remain options.
Differences in units of sigma = the across-simulation scatter of complex refine 4 (100 historical mocks),
`analyse_convergence.py` -> `/pscratch/sd/m/mgatti/st_bench/ensemble/convergence.json`:

| comparison (complex) | mocks | C11 rms diff / sigma: 99% / max | C01 max | first layer |
|---|---|---|---|---|
| refine 4 - refine 1 | 100 | 0.25 / 11.4 (19 coefficients > 1 sigma: finest j1 = 10, j2 = 11 auto pairs, aliasing) | 0.12 | identical |
| refine 8 - refine 4 | 30 | 0.0005 / 0.003 (the 19 aliased: 0.002) | 0.003 | identical |
| row cut, pad 0 - full sphere (refine 4) | 20 | 0.41 / 0.89 | 0.044 | <= 1e-12 |
| pad 1 deg - full | 20 | 0.06 / 0.17 | 0.018 | <= 1e-12 |
| pad 3 deg - full | 20 | 0.06 / 0.13 | 0.004 | <= 1e-12 |
| pad 8 deg - full | 20 | 0.008 / 0.018 | 0.0009 | <= 1e-12 |

(refine 1 gives the same padding sequence: 0.88 / 0.16 / 0.13 / 0.018.)  `pad` widens the per-scale row range by
pad degrees each side; the averaging weights stay those of the mask; pad = 180 reproduces cut = False exactly (CPU test,
lmax 255).  Cost of pad 8 at refine 4: +9% GPU time per set (3.25 vs 2.99 s), JAX peak +1 GiB; in the driver with the
four samples per task 33.1 GB nvidia-smi peak on an A100-40GB (pad 0: 31.3 GB).  Refine 8 and the full sphere need
80 GB (JAX 23.6 / 22.6 GiB per set).  Logs: `/pscratch/sd/m/mgatti/st_bench/ensemble/{mocks_r8,mocks_full_c4,
mocks_pad*_c,mocks_pad*_c4}`, driver test `/pscratch/sd/m/mgatti/st_bench/driver_pad8/`.
