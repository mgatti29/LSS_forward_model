import json
import itertools

import numpy as np
import healpy as hp
from scipy.optimize import minimize
from scipy.special import gammaln

from .maps import convert_to_pix_coord, rotate_and_rebin


# Source clustering in the mock shear maps.
#
# Signal: the shear of each shell is weighted by 1 + b(z) delta, with a source bias that evolves
# inside the tomographic bin, b(z) = b [1 + s (z - zbar)].
# Noise: the variance of the (rotated) data shape noise in pixel p is multiplied by
# h(lambda_p D_p) / h(lambda_p), where h(x) = E[1/N | N > 0] for N ~ Poisson(x), D is the projected
# source-density modulation and lambda_p the expected number of sources in the pixel (depth).
# For lambda -> infinity this is 1/D, the previous ('inverse_density') prescription.


def bin_mean_redshift(ngal_glass, zeff_glass):
    """
    n(z)-weighted mean redshift of each tomographic bin.

    Parameters
    ----------
    ngal_glass : array (ntomo, nshell)
        n(z) weights of each shell.
    zeff_glass : array (nshell,)
        Effective redshift of each shell.

    Returns
    -------
    zbar : np.ndarray (ntomo,)
    """
    ngal_glass = np.asarray(ngal_glass)
    zbar = np.zeros(len(ngal_glass))
    for tomo in range(len(ngal_glass)):
        zbar[tomo] = np.sum(ngal_glass[tomo]*zeff_glass)/np.sum(ngal_glass[tomo])
    return zbar


def shell_bias(ngal_glass, zeff_glass, bias_sc, bias_sc_slope=None):
    """
    Source bias of each tomographic bin and shell, b_t [1 + s_t (z_shell - zbar_t)].

    Parameters
    ----------
    ngal_glass : array (ntomo, nshell)
        n(z) weights of each shell.
    zeff_glass : array (nshell,)
        Effective redshift of each shell.
    bias_sc : array (ntomo,)
        Source bias b_t of each bin.
    bias_sc_slope : array (ntomo,), optional
        Slope s_t of the bias inside the bin. None (or 0) gives a constant bias.

    Returns
    -------
    bias : np.ndarray (ntomo, nshell)
    """
    zbar = bin_mean_redshift(ngal_glass, zeff_glass)
    bias = np.zeros((len(ngal_glass), len(zeff_glass)))
    for tomo in range(len(ngal_glass)):
        slope = 0. if bias_sc_slope is None else bias_sc_slope[tomo]
        bias[tomo] = bias_sc[tomo]*(1 + slope*(np.asarray(zeff_glass) - zbar[tomo]))
    return bias


# expected inverse count of a Poisson variable, tabulated once
_x_table = np.geomspace(1e-3, 300., 400)
_h_table = None


def expected_inverse_count(x):
    """
    h(x) = E[1/N | N > 0] for N ~ Poisson(x) = 1/(e^x - 1) sum_{N>=1} x^N / (N! N).

    Tabulated for x <= 300 (log-log interpolation); above, the large-mean expansion
    (1 + 1/x + 2/x^2)/x.

    Parameters
    ----------
    x : array
        Mean of the Poisson distribution.

    Returns
    -------
    h : np.ndarray
    """
    global _h_table
    if _h_table is None:
        _h_table = np.zeros(len(_x_table))
        for i, xx in enumerate(_x_table):
            n = np.arange(1, int(xx + 20*np.sqrt(xx) + 50))
            # log of x^N / N! for the terms, normalised by P(N > 0) = 1 - e^-x
            log_terms = n*np.log(xx) - gammaln(n + 1) - xx
            _h_table[i] = np.sum(np.exp(log_terms)/n)/(-np.expm1(-xx))
    x = np.asarray(x, dtype=float)
    h = np.exp(np.interp(np.log(np.clip(x, _x_table[0], _x_table[-1])), np.log(_x_table), np.log(_h_table)))
    large = x > _x_table[-1]
    if np.any(large):
        # continuous at the end of the table
        expansion = lambda v: (1 + 1/v + 2/v**2)/v
        h[large] = expansion(x[large])*_h_table[-1]/expansion(_x_table[-1])
    return h


def noise_modulation(d_tot, lam, noise_model='poisson'):
    """
    Modulation of the shape-noise variance by source clustering.

    Parameters
    ----------
    d_tot : array
        Projected source-density modulation D (1 on average).
    lam : array
        Expected number of sources in the pixel without source clustering (same shape as d_tot).
    noise_model : str
        'poisson': h(lam D) / h(lam); 'inverse_density': 1 / D.

    Returns
    -------
    r : np.ndarray
        Variance modulation (0 where D <= 0).
    """
    d_tot = np.asarray(d_tot, dtype=float)
    r = np.zeros(len(d_tot))
    good = d_tot > 0
    if noise_model == 'inverse_density':
        r[good] = 1./d_tot[good]
    elif noise_model == 'poisson':
        lam = np.asarray(lam, dtype=float)
        r[good] = expected_inverse_count(lam[good]*d_tot[good])/expected_inverse_count(lam[good])
    else:
        raise ValueError("noise_model must be 'poisson' or 'inverse_density'")
    return r


def fracdet_map(cats, nside_maps, nside_sub=4096, rot=0, delta_rot=0.):
    """
    Observed fraction of each pixel: share of its NSIDE-nside_sub sub-pixels with at least one source
    (all tomographic bins together). RING ordering, in the rotated frame of the mock.

    Parameters
    ----------
    cats : dict
        Per bin catalogue with 'ra', 'dec'.
    nside_maps : int
        NSIDE of the maps.
    nside_sub : int
        NSIDE of the sub-pixels.
    rot, delta_rot :
        Rotation of the catalogue (as in rotate_and_rebin).

    Returns
    -------
    fracdet : np.ndarray (npix,)
    """
    occupied = np.zeros(hp.nside2npix(nside_sub), dtype=np.float32)
    for tomo in cats.keys():
        pix_ = convert_to_pix_coord(cats[tomo]['ra'], cats[tomo]['dec'], nside=nside_sub*2)
        pix = rotate_and_rebin(pix_, nside_sub, rot, delta_=delta_rot)
        occupied[pix] = 1.
    # average the sub-pixels of each pixel (NESTED ordering keeps them contiguous)
    occupied_nest = hp.reorder(occupied, r2n=True)
    fracdet_nest = occupied_nest.reshape(-1, (nside_sub//nside_maps)**2).mean(axis=1)
    return hp.reorder(fracdet_nest, n2r=True)


def expected_counts_map(pix, nside_maps, fracdet):
    """
    Expected number of sources per pixel without source clustering, lambda_p = nbar * fracdet_p.

    Parameters
    ----------
    pix : array
        Pixel of each galaxy of the bin (rotated frame).
    nside_maps : int
        NSIDE of the maps.
    fracdet : array (npix,)
        Observed fraction of each pixel (fracdet_map).

    Returns
    -------
    lam : np.ndarray (npix,)
        0 in empty pixels.
    """
    counts = np.bincount(pix, minlength=hp.nside2npix(nside_maps))
    nbar = len(pix)/np.sum(fracdet)
    lam = np.zeros(hp.nside2npix(nside_maps))
    good = (fracdet > 0) & (counts > 0)
    lam[good] = np.clip(nbar*fracdet[good], 1e-3, None)
    return lam


# Calibration of the noise rescaling (corr_variance, coeff_kurtosis, A_corr)
# ---------------------------------------------------------------------------
#
# As in the previous model, the rescaled noise maps are matched to the second and fourth moments of
# the randomly rotated data. The three coefficients are calibrated on a grid of (b, s) and fitted per
# bin with low-order polynomials; the fit is stored as JSON:
#   {'format': 'SC_v2_polynomial', 'meta': {...},
#    'corr_variance_fit': [per bin: {'names', 'exponents', 'coeffs', 'rms_residual', 'default'}], ...}
# and each coefficient is  y = sum_k coeffs[k] * prod_j param_j ** exponents[k][j].

SC_KEYS = ['corr_variance', 'coeff_kurtosis', 'A_corr']


# ------------------------------------------------------------------------------------------------------------
# Per-realisation analytic noise normalisation (optional, sc_noise_norm != 'calibrated'; 2026-12-13, not default)
#
# Both mock makers produce the noise F(p) sqrt(r_p) n_p, with r = h(lam D)/h(lam) and n_p the pixel noise of the
# randomly rotated observed catalogue.  Under independent uniform rotations n_p = sum_i a_i exp(i phi_i), so
#   m1_p = E|n_p|^2 = S2,   m2_p = E|n_p|^4 = 2 S2^2 - S4,   S_k = sum_i |a_i|^k        (exact, any N)
# (weighted mean: a_i = w_i |e_i| / sum w; BFD count estimator: see bfd_utils).  The normalisations:
#   'analytic'      F^2 = 1/c_v, c_v = sum_M r m1 / sum_M m1: the expected noise variance on the mask equals that of
#                   the rotated catalogue in every realisation (no fixed-cosmology calibration, no extra rotation).
#   'analytic_m4'   F^2(p) = c (m1_p/<m1>_geo)^gamma: c, gamma such that the expected sum over the mask of
#                   |e|^2 and of |e|^4 equal those of the rotated catalogue (the historical calibration targets);
#                   only the observed catalogue's own variance pattern is reshaped, the simulated modulation r is
#                   kept.  gamma: the root of the fourth-moment condition closest to 0.
# Prototype and validation: Projects/sc_noise_unified (DERIVATION.md); store fiber
# weak-lensing/source-clustering/unified-noise-normalisation.
# ------------------------------------------------------------------------------------------------------------

SC_NOISE_NORMS = ('calibrated', 'analytic', 'analytic_m4', 'lpor')


def weighted_noise_moments(pix, w, e1, e2, npix):
    """Exact E|n|^2, E|n|^4 per pixel of n = sum w e_rot / sum w under random rotations of the shapes.

    Returns m1, m2 (npix arrays, 0 where sum w == 0)."""
    a2 = (w*w)*(e1*e1 + e2*e2)
    W = np.bincount(pix, weights=w, minlength=npix)
    S2 = np.bincount(pix, weights=a2, minlength=npix)
    S4 = np.bincount(pix, weights=a2*a2, minlength=npix)
    m1 = np.zeros(npix)
    m2 = np.zeros(npix)
    ok = W != 0
    m1[ok] = S2[ok]/W[ok]**2
    m2[ok] = 2*m1[ok]**2 - S4[ok]/W[ok]**4
    return m1, m2


def analytic_noise_normalisation(r, m1, m2=None, method='analytic', gamma_max=3.0):
    """Per-pixel noise variance factor F^2 for the noise F sqrt(r) n (arrays restricted to the observed pixels).

    method 'analytic': F^2 = sum m1 / sum r m1 (constant).  'analytic_m4': F^2 = c f^gamma, f = m1 normalised by
    its geometric mean, (c, gamma) matching sum F^2 r m1 = sum m1 and sum F^4 r^2 m2 = sum m2 (needs m2).
    Returns (F2, info) with info: cv, gamma, c, solved, excess_before, excess_after."""
    r = np.asarray(r, dtype=float)
    m1 = np.asarray(m1, dtype=float)
    T1 = np.sum(m1)
    cv = float(np.sum(r*m1)/T1)
    if method == 'analytic':
        return np.full(len(r), 1.0/cv), dict(cv=cv, gamma=0.0, c=1.0/cv, solved=True)
    if method != 'analytic_m4':
        raise ValueError(f'method must be one of {SC_NOISE_NORMS[1:]}')
    from scipy.optimize import brentq
    m2 = np.asarray(m2, dtype=float)
    pos = m1 > 0
    lf = np.zeros(len(m1))
    lf[pos] = np.log(m1[pos])
    lf[pos] -= np.mean(lf[pos])                 # geometric-mean normalised feature; m1 = 0 pixels carry no noise
    T2 = np.sum(m2)

    def excess(g):
        p = np.exp(g*lf)
        return np.sum(p*p*r*r*m2)*T1**2/(np.sum(p*r*m1)**2*T2) - 1.0

    e0 = excess(0.0)
    gamma, solved = 0.0, e0 == 0
    if not solved:
        direction = -1.0 if abs(excess(-1e-3)) < abs(e0) else 1.0
        prev = 0.0
        for g in direction*np.geomspace(1e-3, gamma_max, 60):
            if np.sign(excess(g)) != np.sign(e0):
                gamma, solved = brentq(excess, min(prev, g), max(prev, g), xtol=1e-12), True
                break
            prev = g
        if not solved:                          # no root in range: smallest |excess| on the grid (reported)
            grid = direction*np.geomspace(1e-3, gamma_max, 200)
            gamma = float(grid[np.argmin(np.abs([excess(g) for g in grid]))])
    p = np.exp(gamma*lf)
    c = T1/np.sum(p*r*m1)
    return c*p, dict(cv=cv, gamma=float(gamma), c=float(c), solved=bool(solved), excess_before=float(e0),
                     excess_after=float(excess(gamma)))


def match_noise_moments(x, y):
    """
    Variance and kurtosis rescaling of the mock noise to the data (previous calibration objective).

    Parameters
    ----------
    x : array
        e1^2 + e2^2 of the mock noise maps (per pixel).
    y : array
        e1^2 + e2^2 of the randomly rotated data (per pixel).

    Returns
    -------
    corr_variance, coeff_kurtosis, A_corr : float
    """
    corr_variance = np.mean(x)/np.mean(y)

    def objective(params):
        coeff_kurtosis, A_corr = params
        factor = 1/(A_corr*corr_variance)*(1 + coeff_kurtosis*x)
        second = np.mean(x*factor)/np.mean(y) - 1
        fourth = np.mean((x*factor)**2)/np.mean(y**2) - 1
        return second**2 + fourth**2

    result = minimize(objective, [0.01, 0.995], bounds=[(-1, 1), (0.9, 1.1)])
    return corr_variance, result.x[0], result.x[1]


def calibrate_SC_noise(ngal_glass, zeff_glass, fields, cats, nside_maps, grid, noise_model='poisson',
                       rot=0, delta_rot=0., seed=0):
    """
    Calibrate the noise rescaling for each point of a grid of source-clustering parameters.

    Parameters
    ----------
    ngal_glass, zeff_glass : arrays
        n(z) weights (ntomo, nshell) and effective redshift of each shell.
    fields : dict
        Must contain 'density' (nshell, npix).
    cats : dict
        Per bin data catalogue (ra, dec, e1, e2, w).
    nside_maps : int
        NSIDE of the maps.
    grid : list of dict
        Points {'b': ..., 's': ...}; the same values are used for all bins.
    noise_model : str
        'poisson' or 'inverse_density'.
    rot, delta_rot :
        Rotation of the catalogue.
    seed : int
        Seed of the random rotations.

    Returns
    -------
    calib : list of dict
        {'b', 's', 'corr_variance': [per bin], 'coeff_kurtosis': [...], 'A_corr': [...]}.
    """
    from .lensing import apply_random_rotation

    ntomo = len(ngal_glass)
    npix = hp.nside2npix(nside_maps)
    fracdet = fracdet_map(cats, nside_maps, rot=rot, delta_rot=delta_rot)
    calib = []
    for point in grid:
        bias = shell_bias(ngal_glass, zeff_glass, [point['b']]*ntomo, [point.get('s', 0.)]*ntomo)
        np.random.seed(seed)
        row = {'b': point['b'], 's': point.get('s', 0.), 'corr_variance': [], 'coeff_kurtosis': [], 'A_corr': []}
        for tomo in range(ntomo):
            d_tot = np.zeros(npix)
            for i in range(len(fields['density'])):
                d_tot += ngal_glass[tomo, i]*(1 + bias[tomo, i]*fields['density'][i])

            pix_ = convert_to_pix_coord(cats[tomo]['ra'], cats[tomo]['dec'], nside=nside_maps*2)
            pix = rotate_and_rebin(pix_, nside_maps, rot, delta_=delta_rot)
            lam = expected_counts_map(pix, nside_maps, fracdet)
            d_gal = d_tot[pix]
            noise_scale = d_gal*np.sqrt(noise_modulation(d_gal, lam[pix], noise_model))
            w = cats[tomo]['w']

            n_map = np.bincount(pix, weights=w, minlength=npix)
            n_map_sc = np.bincount(pix, weights=w*d_gal, minlength=npix)
            mask = n_map_sc != 0
            e1, e2 = apply_random_rotation(cats[tomo]['e1']*noise_scale, cats[tomo]['e2']*noise_scale)
            e1_ref, e2_ref = apply_random_rotation(cats[tomo]['e1'], cats[tomo]['e2'])
            e1_map = np.bincount(pix, weights=e1*w, minlength=npix)[mask]/n_map_sc[mask]
            e2_map = np.bincount(pix, weights=e2*w, minlength=npix)[mask]/n_map_sc[mask]
            e1_ref_map = np.bincount(pix, weights=e1_ref*w, minlength=npix)[mask]/n_map[mask]
            e2_ref_map = np.bincount(pix, weights=e2_ref*w, minlength=npix)[mask]/n_map[mask]

            corr_variance, coeff_kurtosis, A_corr = match_noise_moments(e1_map**2 + e2_map**2,
                                                                        e1_ref_map**2 + e2_ref_map**2)
            row['corr_variance'].append(corr_variance)
            row['coeff_kurtosis'].append(coeff_kurtosis)
            row['A_corr'].append(A_corr)
        print(f"b={row['b']:.3f} s={row['s']:.3f}: corr_variance {np.round(row['corr_variance'], 4)}, "
              f"coeff_kurtosis {np.round(row['coeff_kurtosis'], 4)}, A_corr {np.round(row['A_corr'], 4)}")
        calib.append(row)
    return calib


def fit_SC_corrections(calib, names=('b', 's'), degree=2):
    """
    Fit the calibrated noise rescaling per tomographic bin with polynomials in `names`.

    Parameters
    ----------
    calib : list of dict
        calibrate_SC_noise output.
    names : tuple
        Parameters of the polynomial; those that do not vary in the grid are held fixed.
    degree : int
        Total degree of the polynomial.

    Returns
    -------
    SC_corrections : dict
        {'format': 'SC_v2_polynomial', 'meta': {...}, 'corr_variance_fit': [per bin], ...}.
    """
    params = np.array([[row[name] for name in names] for row in calib], dtype=float)
    varying = [j for j in range(len(names)) if np.ptp(params[:, j]) > 0]
    fixed = {names[j]: float(params[0, j]) for j in range(len(names)) if j not in varying}
    used = [names[j] for j in varying]
    exponents = [e for e in itertools.product(range(degree + 1), repeat=len(used)) if sum(e) <= degree]
    exponents = np.array(sorted(exponents, key=lambda e: (sum(e), e)))
    design = np.ones((len(calib), len(exponents)))
    for k, exponent in enumerate(exponents):
        for j, column in enumerate(varying):
            design[:, k] *= params[:, column]**exponent[j]

    SC_corrections = {'format': 'SC_v2_polynomial',
                      'meta': {'names': used, 'degree': degree, 'fixed': fixed, 'npoints': len(calib)}}
    for key in SC_KEYS:
        SC_corrections[key + '_fit'] = []
        for tomo in range(len(calib[0][key])):
            y = np.array([row[key][tomo] for row in calib])
            coeffs = np.linalg.lstsq(design, y, rcond=None)[0]
            residual = y - design @ coeffs
            SC_corrections[key + '_fit'].append({'names': used, 'exponents': exponents.tolist(),
                                                 'coeffs': coeffs.tolist(),
                                                 'rms_residual': float(np.sqrt(np.mean(residual**2))),
                                                 'default': fixed})
    return SC_corrections


def save_SC_calibration(path, SC_corrections, **extra):
    """Write fit_SC_corrections output (plus JSON-serialisable extra entries) to a JSON file."""
    out = dict(SC_corrections)
    out.update(extra)
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)


def load_SC_calibration(path):
    """Read a noise-rescaling calibration written by save_SC_calibration."""
    with open(path) as f:
        return json.load(f)


def evaluate_SC_correction(fit, b, s=0.):
    """
    Value of one fitted coefficient at (b, s).

    Parameters
    ----------
    fit : dict or callable
        One entry of SC_corrections['..._fit'] (polynomial dict), or a callable of b (previous format).
    b, s : float
        Source bias and its slope.

    Returns
    -------
    value : float
    """
    if callable(fit):
        return float(fit(b))
    values = dict(fit['default'])
    values.update({'b': b, 's': s})
    value = 0.
    for coeff, exponent in zip(fit['coeffs'], fit['exponents']):
        term = coeff
        for name, power in zip(fit['names'], exponent):
            term *= values.get(name, 0.)**power
        value += term
    return value


# -------------------------------------------------------------------------------------------------------------------
# Observed-SC removal + simulated-SC injection ('lpor' prescription, 2026-12-18; Projects/sc_noise_unified)
#
#   noise(p) = sqrt(c_t r(p)) n(p),   r(p) = [h_c(mu D) / h_c(mu)](p) / r_hat(p)
#
# n = rotated observed shape noise (it carries the OBSERVED source clustering), r_hat = h_c(mu (1 + delta_hat)) / h_c(mu)
# the observed-SC modulation estimated once from the data counts (leave-one-pixel-out selection-aware Wiener
# reconstruction with leave-one-out rescaling, LPO-r), mu = selection-aware expected count per pixel (fracdet x NN
# selection), D the simulated projected source density of the mock (any cosmology / density field), h_c(x) =
# E[1/N | N >= c] (c = 1 mdet, 3 BFD count estimator) and c_t the analytic per-realisation variance normalisation
# (sum of the expected noise variance equal to the rotated data's; no kurtosis matching).  The data-derived products
# (mu, r_hat) are precomputed once per sample (load_sc_removal); nothing is reconstructed or calibrated per mock.
# -------------------------------------------------------------------------------------------------------------------
_hc_x = np.exp(np.linspace(np.log(1e-3), np.log(300.), 3000))
_hc_tables = {}
_sc_removal_cache = {}
SC_REMOVAL_D_MIN = 0.05            # floor of the projected density D (negative/near-zero weights; validation: 'modH')


def expected_inverse_count_truncated(x, c=1):
    """
    h_c(x) = E[1/N | N >= c] for N ~ Poisson(x) (tabulated log-log for x <= 300, large-mean expansion above).

    c = 1 is expected_inverse_count on a finer table (relative difference < 1e-4); c = 3 is the BFD count estimator
    (fixed mask N >= 3).
    """
    c = int(c)
    if c not in _hc_tables:
        tab = np.zeros(len(_hc_x))
        for i, xx in enumerate(_hc_x):
            n = np.arange(1, int(xx + 20*np.sqrt(xx) + 60))
            p = np.exp(n*np.log(xx) - gammaln(n + 1) - xx)
            k = n >= c
            tab[i] = np.sum(p[k]/n[k])/np.sum(p[k]) if np.sum(p[k]) > 0 else 1./c
        _hc_tables[c] = tab
    tab = _hc_tables[c]
    x = np.asarray(x, dtype=float)
    h = np.exp(np.interp(np.log(np.clip(x, _hc_x[0], _hc_x[-1])), np.log(_hc_x), np.log(tab)))
    big = x > _hc_x[-1]
    if np.any(big):
        e = lambda v: (1 + 1/v + 2/v**2)/v
        h[big] = e(x[big])*tab[-1]/e(_hc_x[-1])
    return h


def load_sc_removal(path):
    """
    Precomputed observed-SC removal product of one sample (Projects/sc_noise_unified/production/make_sc_removal.py),
    cached per path: dict with nside, c (Poisson truncation), meta (provenance) and per bin t the sorted data-frame
    RING pixels idx[t] and float32 mu[t], rhat[t] on them.
    """
    path = str(path)
    if path not in _sc_removal_cache:
        z = np.load(path, allow_pickle=False)
        ntomo = int(z['ntomo'])
        out = {'nside': int(z['nside']), 'c': int(z['c']), 'meta': str(z['meta']), 'path': path,
               'version': str(z['version']) if 'version' in z.files else 'v1',
               'idx': [z[f'idx_{t}'] for t in range(ntomo)], 'mu': [z[f'mu_{t}'] for t in range(ntomo)],
               'rhat': [z[f'rhat_{t}'] for t in range(ntomo)]}
        for t in range(ntomo):
            if np.any(np.diff(out['idx'][t]) <= 0):
                raise ValueError(f'{path}: idx_{t} must be strictly increasing')
            if not (np.all(np.isfinite(out['mu'][t])) and np.all(out['mu'][t] > 0) and
                    np.all(np.isfinite(out['rhat'][t])) and np.all(out['rhat'][t] > 0)):
                raise ValueError(f'{path}: mu_{t} / rhat_{t} must be finite and positive')
        _sc_removal_cache[path] = out
    return _sc_removal_cache[path]


def sc_removal_lookup(prod, tomo, pix):
    """(mu, rhat) at the data-frame pixels pix of bin tomo; every pixel must belong to the product footprint."""
    idx = prod['idx'][tomo]
    j = np.searchsorted(idx, pix)
    j = np.clip(j, 0, len(idx) - 1)
    bad = idx[j] != pix
    if np.any(bad):
        raise ValueError(f"{np.sum(bad)} pixels of bin {tomo} are outside the SC-removal footprint "
                         f"({prod['path']}); was the product built from this catalogue?")
    return prod['mu'][tomo][j].astype(float), prod['rhat'][tomo][j].astype(float)


def sc_removal_attach(prod, cats, nside):
    """
    Per-galaxy (mu, rhat) of a catalogue, looked up ONCE (data-derived, independent of the mock): returns a shallow
    copy of the product dict with 'gal' = [(mu_t, rhat_t) float32 per galaxy of cats[t]] and 'gal_n' (catalogue
    lengths, checked by make_WL_sample).  The data-frame pixel is the one make_WL_sample uses (NSIDE 2 nside rebinned
    to nside, rot 0).  Without it make_WL_sample does the same lookup per call (identical result).
    """
    from .maps import convert_to_pix_coord, rotate_and_rebin
    prod = load_sc_removal(prod) if isinstance(prod, str) else prod
    if prod['nside'] != nside:
        raise ValueError('sc_removal product does not match nside')
    gal, n = [], []
    for t in range(len(prod['idx'])):
        pix0 = rotate_and_rebin(convert_to_pix_coord(cats[t]['ra'], cats[t]['dec'], nside=nside*2), nside, 0, delta_=0)
        mu, rh = sc_removal_lookup(prod, t, pix0)
        gal.append((mu.astype(np.float32), rh.astype(np.float32)))
        n.append(len(pix0))
    return dict(prod, gal=gal, gal_n=n)


def sc_removal_modulation(d, mu, rhat, c=1, d_min=SC_REMOVAL_D_MIN):
    """r = h_c(mu max(D, d_min)) / h_c(mu) / r_hat: simulated-SC modulation over the removed observed one."""
    d = np.maximum(np.asarray(d, dtype=float), d_min)
    return expected_inverse_count_truncated(mu*d, c)/expected_inverse_count_truncated(mu, c)/rhat
