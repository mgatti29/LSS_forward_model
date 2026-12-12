# Unified per-realisation SC noise normalisation — derivation (prototype, 2026-12-12)

Status: research prototype. No production default is changed. Code: `scnu.py` (library), `prep_catalogue.py`
(catalogue cache), `analytic.py` (sweep), `mc.py` (Monte Carlo validation), `ia_check.py` (halo IA).
Outputs: `/global/cfs/cdirs/m5099/des_decade_run_outputs/sc_noise_unified/v1/`.

## 1. What the makers do today (GitHub main = push clone a458ea4..b5f3901)

| step | `lensing.make_WL_sample` (DES Y6 mdet, DECADE NGC/SGC) | `bfd_utils._count_estimator_bin` (BFD count) |
|---|---|---|
| density modulation | D_t(p) = Σ_i n_ti (1 + b_t[1+s_t(z_i−z̄_t)] δ_i(p)), simulation frame | same D, object-averaged to the catalogue frame |
| Poisson modulation | per galaxy e_rot · D√r, r = h(λD)/h(λ); map = Σ w(·)/Σ wD ⇒ pixel noise √r_p n_p, n_p = Σ w e_rot/Σ w | √r_p · n_p, n_p = −(1/N_p) R̄⁻¹ Q_p (rotated rows) |
| variance correction | 1/(A_corr · corr_variance(b,s)), quadratic polynomial calibrated on one simulation (Fiducial/1_big, σ8 = 0.815), one seed | 1/c_v, c_v = Σ_M r v / Σ_M v, v_p = V_p c_R/N_p² exact, every realisation |
| 4th-moment correction | (1 + coeff_kurtosis(b,s) · \|n_ref\|²) with n_ref an *independent random rotation* of the data | none |
| halo IA | var_noise = F² r m1/2 (expected), var_IA = ½ numerator_sq/D², cap s = min(1, √(α var_noise/var_IA)), noise × √(1 − s² var_IA/var_noise) | identical, on s² v |
| order | SC modulation → F → IA subtraction/cap | SC modulation → 1/c_v → IA subtraction/cap |

Key identity: in *both* makers the mock pixel noise is exactly `e_mock(p) = F(p) √r_p n_p`, with n_p the pixel noise
of the randomly rotated observed catalogue in that sample's own estimator (the per-galaxy D cancels inside a
pixel). The only difference is F. The historical mdet F was a Monte Carlo fit of ⟨r|n|²⟩/⟨|n|²⟩ at one cosmology;
the BFD c_v is its exact expectation at the realised r. Why they differ: BFD was rebuilt on the count estimator
(2026-11-20) where the pixel variance is analytic; mdet kept the 2026-10 emulator. (Verified exactly by
`mc.py: reproduce_make_WL_sample`.)

## 2. Exact expected pixel moments under random rotations

Write n_p = Σ_i a_i u_i (complex), u_i = e^{iφ_i}, φ_i iid uniform (spin-2 rotation of every row), a_i ≥ 0.
x_p = |n_p|² = e1² + e2² (the historical moment variable).

* E[x] = Σ a_i² ≡ S2
* E[x²] = E|Σ a u|⁴ = Σ_{ijkl} a_i a_j a_k a_l E[u_i u_j ū_k ū_l] = 2 S2² − S4, S4 = Σ a_i⁴
  (pairings i=k,j=l and i=l,j=k, minus the double-counted i=j=k=l). Exact for any N, no Gaussian assumption;
  the −S4 term is the sparse-pixel (few galaxies, heavy |e|) correction (one galaxy: E x² = a⁴, not 2a⁴).

Estimators:
* mdet/DECADE: a_i = w_i |e_i| / Σ_p w ⇒ m1 = Σ w²|e|²/W², m2 = 2m1² − Σ w⁴|e|⁴/W⁴.
* BFD count: Q_p = Σ_rows q_i u_i (galaxies and selection pseudo-rows; |q| rotation-invariant), n = A Q/N with
  A = R̄_lib⁻¹. x = Qᵀ M Q/N², M = AᵀA = α I + traceless. Write QᵀMQ = α|Q|² + Re(β̄ Q²), α = tr M/2,
  β = (M11−M22)/2 + i M12. Phase averaging kills E[|Q|² Q²] and E[Re(β̄²Q⁴)], so
  m1 = α V2/N², m2 = (α² + |β|²/2)(2V2² − V4)/N⁴, V2 = Σ|q|², V4 = Σ|q|⁴. (α = c_R of the count code;
  |β|²/α² ≈ 1e-7 for the N3 R̄.)

These are catalogue + pixelisation quantities only: cached per sample, bin and rotation (`prep_catalogue.py`).

## 3. Per-realisation variance normalisation (B)

Mock expected pixel variance F² r m1. Requiring the global expected noise budget of the mask to equal the observed
one, Σ_M F² r m1 = Σ_M m1, with F constant: F² = 1/c_v, c_v = Σ r m1/Σ m1 — exactly the BFD count rule, now with
m1 of each estimator. It uses the expected (rotation-invariant) m1, never the measured variance of a rotation, so
the realised noise keeps its natural stochastic fluctuation. It depends automatically on cosmology and SC parameters
(through D), n(z) (through D and λ), footprint/mask and rotation (through the cached m1 and the pixel mapping).
The spatial pattern r_p (correlation of noise amplitude with the simulated source density) is untouched: B only
fixes one number per bin.

## 4. Fourth moment (C)

Expected global 4th moment of the mock: Σ F⁴ r² m2, target Σ m2. With F constant (B), the excess
K = [Σ r² m2/Σ m2]/[Σ r m1/Σ m1]² − 1 > 0 in general: the simulated modulation adds variance heterogeneity on top
of that already in the observed catalogue (depth, weights, Poisson counts and the *real* source clustering — the
double-counted part).

Rescaling family: F² = c f_p^γ, f_p > 0 a deterministic pixel feature normalised to geometric mean 1.
* c is fixed in closed form by the 2nd moment; γ by one 1-D root (brentq) of the 4th-moment condition.
* Positive by construction, smooth, monotone, no clipping; at γ → 0 it reduces to B.
* Features: 'data' f = m1 (shrinks the observed-catalogue variance pattern — the place where the real SC lives;
  r untouched, so the simulated SC modulation is preserved exactly), 'sc' f = r (damps the simulated modulation,
  F²r ∝ r^{1+γ}), 'total' f = r m1.
* The historical linear form (1 + B·feature) is not used: with B < 0 it can turn negative for large-variance pixels.

## 5. Halo IA

Order: SC modulation → global normalisation (B or C, on the pure noise budget) → IA self-term subtraction with the
local cap. Then per pixel the expected total white variance (residual noise G²F²r m1 + capped IA self term
s² var_IA) equals F² r m1, so the normalised budget includes the IA self term once; normalising after the
subtraction would re-inflate the noise and double count the IA. The correlated IA signal is never part of the
budget (only the cap touches it). 4th moment: the total white field G n + s I_w has
E|·|⁴ = G⁴E|n|⁴ + s⁴E|I_w|⁴ + 4G²s²E|n|²E|I_w|²; Gaussian parts conserve 2(var)², the non-Gaussian
corrections are −G⁴ F⁴r² S4 (reduced noise sparse-pixel term) and −s⁴ Σ|m|⁴/N̄⁴ (few carriers). The latter
needs Σ|m_k|⁴ per pixel, which halo_ia does not provide yet; measured empirically in `ia_check.py`.

## 6. Production smoothing

For noise with pixel variance field σ²_p, a linear filter K gives local variance Σ_q K²_pq σ²_q, so the *global*
smoothed variance is ∝ Σ σ² (B transfers to every scale, up to mask edges and E/B splitting), but the smoothed
4th moment depends on the spatial correlation of σ² (heterogeneity of K² * σ²), not on the pixel 4th moment. A
pixel-level C fix acts mostly on pixel-white heterogeneity and need not transfer; quantified in `mc.py`
(het_* and E-mode kurtosis).
