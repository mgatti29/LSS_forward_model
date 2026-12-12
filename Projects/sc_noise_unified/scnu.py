"""Unified per-realisation source-clustering (SC) noise normalisation -- prototype (2026-12-12).

Not part of the package; nothing here changes production defaults.  See DERIVATION.md.

Both mock makers produce, in every observed pixel p of a tomographic bin, the noise

    e_mock(p) = F(p) sqrt(r_p) n_p,        r_p = h(lam_p D_p) / h(lam_p)   (SC v2 Poisson modulation)

with n_p the pixel noise of the randomly rotated observed catalogue (make_WL_sample: sum w e_rot / sum w,
the per-galaxy D sqrt(r) scale and the sum w D normalisation cancel inside a pixel; make_BFD_sample count
estimator: -(1/N_p) Rbar^-1 Q_p).  Under independent uniform rotations of the catalogue rows, n_p = sum_i a_i u_i
(complex), u_i = exp(i phi_i), so the exact expected moments of x_p = |n_p|^2 = e1^2 + e2^2 are

    m1_p = E[x_p]   = S2_p                              S2 = sum_i |a_i|^2
    m2_p = E[x_p^2] = 2 S2_p^2 - S4_p                   S4 = sum_i |a_i|^4

(mdet/DECADE: a_i = w_i |e_i| / sum w; BFD: a_i = |q_i| / N_p and an anisotropy factor of Rbar^-1, see
bfd_moments).  They depend only on the catalogue (and on the pixelisation, i.e. the rotation of the mock), so they
are cached.  Per realisation only r_p (simulated density, SC parameters, n(z), lam) changes.

Configurations
  A  historical: mdet/DECADE F^2 = (1 + B |n_ref|^2) / (A_corr corr_variance(b, s)) from the fixed-cosmology
     polynomial; BFD count path: F^2 = 1 / c_v (identical to B).
  B  F^2 = 1 / c_v,  c_v = sum_M r m1 / sum_M m1     (expected noise variance conserved on the mask).
  C  F^2 = c f_p^gamma, (c, gamma) such that sum_M F^2 r m1 = sum_M m1 and sum_M F^4 r^2 m2 = sum_M m2 (expected
     2nd and 4th moments of x conserved); f = m1 ('data': shrinks the observed-catalogue variance pattern, keeps the
     simulated SC modulation r untouched), r ('sc': damps the simulated modulation), r m1 ('total').
"""
import numpy as np
import healpy as hp
from scipy.optimize import brentq
from scipy.special import j1

from LSS_forward_model.source_clustering import noise_modulation, evaluate_SC_correction, shell_bias


# ----------------------------------------------------------------------------------------------------------------
# catalogue moments (cacheable)
# ----------------------------------------------------------------------------------------------------------------

def weighted_moments(pix, w, e1, e2, npix):
    """mdet/DECADE pixel noise sum w e_rot / sum w: exact E|n|^2, E|n|^4 under random rotations, per pixel."""
    a2 = (w * w) * (e1 * e1 + e2 * e2)
    W = np.bincount(pix, weights=w, minlength=npix)
    S2 = np.bincount(pix, weights=a2, minlength=npix)
    S4 = np.bincount(pix, weights=a2 * a2, minlength=npix)
    N = np.bincount(pix, minlength=npix).astype(float)
    mask = W != 0
    m1 = np.zeros(npix)
    m2 = np.zeros(npix)
    m1[mask] = S2[mask] / W[mask] ** 2
    m2[mask] = 2 * m1[mask] ** 2 - S4[mask] / W[mask] ** 4
    return dict(mask=mask, m1=m1, m2=m2, N=N, W=W)


def bfd_anisotropy(Rbar_code):
    """|n|^2 = Q^T M Q / N^2 with M = A^T A, A = Rbar_lib^-1: E|n|^2 = alpha E|Q|^2/N^2,
    E|n|^4 = (alpha^2 + |beta|^2/2) E|Q|^4/N^4."""
    A = np.linalg.inv(-np.asarray(Rbar_code, dtype=float))
    M = A.T @ A
    alpha = 0.5 * (M[0, 0] + M[1, 1])
    beta2 = (0.5 * (M[0, 0] - M[1, 1])) ** 2 + M[0, 1] ** 2
    return alpha, alpha ** 2 + 0.5 * beta2


def bfd_moments(N, V2, V4, Rbar_code, nmin=3):
    """BFD count estimator n_p = -(1/N_p) Rbar_code^-1 Q_p; V2 = sum_rows |q|^2, V4 = sum_rows |q|^4 (all rows,
    galaxies and selection pseudo-rows, as make_bfd_map_count)."""
    alpha, kappa = bfd_anisotropy(Rbar_code)
    mask = N >= max(nmin, 1)
    m1 = np.zeros(len(N))
    m2 = np.zeros(len(N))
    m1[mask] = alpha * V2[mask] / N[mask] ** 2
    m2[mask] = kappa * (2 * V2[mask] ** 2 - V4[mask]) / N[mask] ** 4
    return dict(mask=mask, m1=m1, m2=m2, N=N)


# ----------------------------------------------------------------------------------------------------------------
# SC modulation
# ----------------------------------------------------------------------------------------------------------------

def density_modulation(density, ngal_glass, zeff_glass, b, s, pixels):
    """D_t(p) = sum_i n_ti (1 + b_t[1 + s_t(z_i - zbar_t)] delta_i(p)) on `pixels`, for every bin t."""
    ntomo = len(ngal_glass)
    bias = shell_bias(ngal_glass, zeff_glass, b, s)
    D = np.zeros((ntomo, len(pixels)))
    for i in range(len(density)):
        if not np.any(ngal_glass[:, i]):
            continue
        d = density[i][pixels]
        for t in range(ntomo):
            if ngal_glass[t, i]:
                D[t] += ngal_glass[t, i] * (1 + bias[t, i] * d)
    return D


def modulation(D, lam):
    """r = h(lam D)/h(lam) (0 where D <= 0, as noise_modulation)."""
    return noise_modulation(D, lam, 'poisson')


# ----------------------------------------------------------------------------------------------------------------
# normalisations
# ----------------------------------------------------------------------------------------------------------------

def norm_B(r, m1):
    """F^2 = 1/c_v, c_v = sum r m1 / sum m1 (arrays restricted to the mask)."""
    cv = np.sum(r * m1) / np.sum(m1)
    return np.full(len(r), 1.0 / cv), dict(cv=float(cv))


def _feature(kind, r, m1):
    if kind == 'data':
        f = m1
    elif kind == 'sc':
        f = np.where(r > 0, r, np.min(r[r > 0]))
    elif kind == 'total':
        f = np.where(r > 0, r * m1, np.min((r * m1)[r > 0]))
    else:
        raise ValueError(kind)
    return f / np.exp(np.mean(np.log(f)))          # geometric-mean normalised


def norm_C(r, m1, m2, kind='data', bracket=(-3.0, 3.0)):
    """F^2 = c f^gamma with the expected 2nd and 4th moments of x matched to the catalogue (sum over the mask)."""
    f = _feature(kind, r, m1)
    lf = np.log(f)
    T1, T2 = np.sum(m1), np.sum(m2)

    def excess(g):
        p = np.exp(g * lf)
        return np.sum(p * p * r * r * m2) * T1 ** 2 / (np.sum(p * r * m1) ** 2 * T2) - 1.0

    e0 = excess(0.0)
    # smallest correction: the root closest to gamma = 0 on the side where the excess decreases
    ok = False
    gamma = 0.0
    if e0 != 0:
        step = 1e-3
        direction = -1.0 if abs(excess(-step)) < abs(e0) else 1.0
        prev = 0.0
        for g in direction * np.geomspace(1e-3, bracket[1], 60):
            if np.sign(excess(g)) != np.sign(e0):
                gamma = brentq(excess, min(prev, g), max(prev, g), xtol=1e-12)
                ok = True
                break
            prev = g
        if not ok:
            grid = direction * np.geomspace(1e-3, bracket[1], 200)
            gamma = float(grid[np.argmin(np.abs([excess(g) for g in grid]))])
    p = np.exp(gamma * lf)
    c = T1 / np.sum(p * r * m1)
    F2 = c * p
    return F2, dict(gamma=float(gamma), c=float(c), solved=ok, excess_before=float(e0),
                    excess_after=float(excess(gamma)), F2_min=float(F2.min()), F2_max=float(F2.max()),
                    F2_p999=float(np.quantile(F2, 0.999)), F2_p001=float(np.quantile(F2, 0.001)))


def sc_coefficients(SC_corrections, b, s):
    """Historical (corr_variance, coeff_kurtosis, A_corr) per bin from the fixed-cosmology polynomial."""
    out = []
    for t in range(len(b)):
        out.append([evaluate_SC_correction(SC_corrections[k + '_fit'][t], b[t], s[t])
                    for k in ('corr_variance', 'coeff_kurtosis', 'A_corr')])
    return np.array(out)


def expected_A(r, m1, m2, cv, B, A):
    """Expected sum moments of config A (mdet/DECADE) with var_ = |n_ref|^2 of an independent rotation:
    E[F^2] = (1 + B m1)/(A cv), E[F^4] = (1 + 2 B m1 + B^2 m2)/(A cv)^2."""
    EF2 = (1 + B * m1) / (A * cv)
    EF4 = (1 + 2 * B * m1 + B * B * m2) / (A * cv) ** 2
    return np.sum(EF2 * r * m1), np.sum(EF4 * r * r * m2)


def moment_ratios(F2, r, m1, m2):
    """(sum F^2 r m1 / sum m1, sum F^4 r^2 m2 / sum m2): expected 2nd/4th moments of x relative to the data."""
    return float(np.sum(F2 * r * m1) / np.sum(m1)), float(np.sum(F2 ** 2 * r * r * m2) / np.sum(m2))


# ----------------------------------------------------------------------------------------------------------------
# map-level measurements
# ----------------------------------------------------------------------------------------------------------------

def tophat_window(lmax, radius_arcmin):
    ell = np.arange(lmax + 1)
    x = ell * np.radians(radius_arcmin / 60.)
    W = np.ones(lmax + 1)
    W[1:] = 2 * j1(x[1:]) / x[1:]
    return W


def smoothed_E(e1, e2, mask_pix, nside, scales, lmin=50, lmax=2000):
    """Production-like KS E mode (lmin <= l <= lmax) smoothed with harmonic top hats; values on mask_pix."""
    npix = hp.nside2npix(nside)
    m1 = np.zeros(npix)
    m2 = np.zeros(npix)
    m1[mask_pix] = e1
    m2[mask_pix] = e2
    alm = hp.map2alm_spin([m1, m2], 2, lmax=lmax)[0]
    ell = np.arange(lmax + 1).astype(float)
    fl = np.zeros(lmax + 1)
    ok = ell >= max(lmin, 2)
    fl[ok] = np.sqrt(ell[ok] * (ell[ok] + 1) / ((ell[ok] + 2) * (ell[ok] - 1)))
    out = {}
    for sc in scales:
        k = hp.alm2map(hp.almxfl(alm, fl * tophat_window(lmax, sc)), nside, lmax=lmax)
        out[sc] = k[mask_pix]
    return out


def map_stats(v):
    v = np.asarray(v, dtype=float)
    c = v - v.mean()
    var = np.mean(c * c)
    return dict(var=float(var), skew=float(np.mean(c ** 3) / var ** 1.5), kurt=float(np.mean(c ** 4) / var ** 2 - 3))


def pixel_stats(e1, e2, edges=None):
    """Historical pixel moments of x = e1^2 + e2^2, tails of e1/sigma."""
    x = e1 * e1 + e2 * e2
    sig = np.sqrt(np.mean(x) / 2)
    z = np.abs(np.concatenate([e1, e2])) / sig
    out = dict(mx=float(np.mean(x)), mx2=float(np.mean(x * x)),
               tail3=float(np.mean(z > 3)), tail5=float(np.mean(z > 5)), tail8=float(np.mean(z > 8)),
               zmax=float(z.max()))
    if edges is not None:
        out['hist'] = np.histogram(np.concatenate([e1, e2]) / sig, bins=edges)[0].tolist()
    return out
