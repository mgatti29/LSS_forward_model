"""Map-level summary statistics of spherical (HEALPix) convergence maps.

Survey independent and GPU free (numpy, scipy, healpy).  The conventions are those of the DES Y6 / DECADE production
scripts (Projects/RR2/run_measurements_DES_DECADE{,_peaks,_minkowski}.py, campaign 2026-04/05), reproduced here so that
the same estimator is applied to new mocks, old mocks and data:

* Kaiser-Squires E mode of the zero-filled pixel shear: map2alm of [e1, e1, e2] (healpy spin-2 convention), times
  sqrt(l(l+1)/((l+2)(l-1))), l < 2 and l < lmin removed, l <= lmax (ks_E_map).
* Mock rotations: the E map is made in the frame the shear is stored in and moved to the data frame by the exact pixel
  permutation of rotate_and_rebin (frame_pixels; rot 0-3 = 0, 180, 90, 270 deg in phi, rot 2, 3 also theta -> pi -
  theta), then transformed again (to_data_frame).  A scalar map needs no sign change; a spin-2 map moved between the
  frames flips its second component for rot 2, 3 (MIRROR).
* Smoothing: harmonic top hat of radius theta, W_l = (P_{l-1} - P_{l+1}) / ((2l+1)(1 - cos theta)), W_0 = 1 (window);
  'gaussian' = FWHM theta (legacy RR2 convention) is available but is a different scale definition.
* The smoothed maps are not re-masked.  The footprint mask is that of the first field of a measurement (bin 0 in
  production): its stored pixels idx_ (production used e2 != 0, identical on all historical and new mocks checked).

Statistics (each returns (values, labels), the production order: combination-major, scale-minor):
* moments: <k_i k_j>, <k_i k_j k_k> over ALL full-sky pixels, i <= j <= k, uncentred (published DES Y3 convention).
* extrema: peaks / minima = pixels strictly above / below all their (up to 8) HEALPix neighbours, tested on the mask
  pixels, neighbours anywhere; histograms in frozen bin edges, keys peaks_<combo>_<scale index> / minima_... (historical
  DES Y6 edges /global/cfs/cdirs/m5099/DESY3/bin_edges.npy; since 2026-12-05 per-sample edges built with the same
  algorithm from extrema pooled over near-fiducial simulations, pooled_extrema_edges / edges_from_fine_counts);
  fields: single maps, pair / triple / all-bin SUMS.
* minkowski_fast: eStats-style unscaled finite differences (V0 pixel count above nu, V1 sum |grad|, V2 curvature sum in
  nu bins) of the field standardised on the mask, 14 thresholds on [-3.5, 3.5] in production.
* pdf (new): histogram of the field on the mask pixels, fraction of mask pixels per bin plus under/overflow; raw, in
  units of the map's own rms, or with a fixed (fiducial) mean and rms (norm, production since 2026-12-05).
* cumulants (new): unstandardised cumulants k_n (n >= 2) of the field on the mask pixels, float64 accumulation.

Maps can be kept in float32 between steps (map_dtype); every reduction is done in float64.
"""
import itertools
from math import comb
import numpy as np
import healpy as hp
from scipy.special import eval_legendre

ROT_ANGLE = (0, 180, 90, 270)
MIRROR = (False, False, True, True)


# ---------------------------------------------------------------- frames and maps
def frame_pixels(nside, rot, delta_rot=0.0, chunk=1 << 22):
    """src[p]: pixel of the rotated (simulation) frame seen at data-frame pixel p, i.e. the pull indices of
    maps.unrotate_map (= rotate_and_rebin of p).  An exact permutation for delta_rot = 0 (NSIDE 1024, 2048)."""
    npix = hp.nside2npix(nside)
    rotator = hp.Rotator(rot=[ROT_ANGLE[rot] + delta_rot, 0, 0], deg=True)
    src = np.empty(npix, np.int64)
    for a in range(0, npix, chunk):
        theta, phi = rotator(*hp.pix2ang(nside, np.arange(a, min(a + chunk, npix))))
        src[a:a + chunk] = hp.ang2pix(nside, np.pi - theta if MIRROR[rot] else theta, phi)
    return src


def sparse_to_map(idx, values, npix, out=None):
    """Zero-filled full map from observed pixels (later calls overwrite earlier ones: merged footprints)."""
    m = np.zeros(npix) if out is None else out
    m[idx] = values
    m[m != m] = 0.0
    return m


def weighted_mean_shear(e1, e2, weights, good=None):
    """Per-bin weighted mean shear (mu1, mu2) over the valid (finite) stored pixels."""
    e1, e2 = np.asarray(e1), np.asarray(e2)            # stored dtype: products as in the historical code
    good = np.isfinite(e1) & np.isfinite(e2) if good is None else good
    w = np.asarray(weights)[good]
    return (np.sum(w*e1[good], dtype=np.float64)/np.sum(w), np.sum(w*e2[good], dtype=np.float64)/np.sum(w))


def sparse_shear_input(d, npix, weights=None, e1=None, e2=None, mask=None, max_bad_frac=1e-3, label=''):
    """Input step shared by the CPU and GPU measurement drivers: one sample's bin (sparse stored pixels d['idx_'],
    d['e1'], d['e2']) written into full-sky maps (e1, e2, bool mask; new zero maps unless given, later calls overwrite
    earlier ones: merged footprints).

    Stored pixels with a non-finite e1 or e2 are set to zero and removed from the mask (the historical Gower St
    production convention: NaN -> 0 and mask = e != 0); more than max_bad_frac of the stored pixels raises.
    weights (per stored pixel, optional): the per-bin weighted mean shear over the valid pixels is removed.
    Returns e1, e2, mask, info = {'n_nonfinite', 'mean' (or None)}."""
    idx = np.asarray(d['idx_'])
    v1, v2 = np.asarray(d['e1']), np.asarray(d['e2'])  # stored dtype kept (bit-identical to the pre-2026-12-08 driver)
    good = np.isfinite(v1) & np.isfinite(v2)
    nbad = int(idx.size - good.sum())
    if nbad > max_bad_frac * idx.size:
        raise ValueError(f'{label}: {nbad} of {idx.size} stored pixels have non-finite shear (> {max_bad_frac:g})')
    mu = None
    if weights is not None:
        mu = weighted_mean_shear(v1, v2, weights, good)
        v1, v2 = v1 - mu[0], v2 - mu[1]
    e1 = np.zeros(npix) if e1 is None else e1
    e2 = np.zeros(npix) if e2 is None else e2
    mask = np.zeros(npix, bool) if mask is None else mask
    e1[idx], e2[idx], mask[idx] = np.where(good, v1, 0.0), np.where(good, v2, 0.0), good
    return e1, e2, mask, dict(n_nonfinite=nbad, mean=None if mu is None else np.array(mu))


def ks_E_map(e1, e2, nside, lmax, lmin, iter=0):
    """Production Kaiser-Squires: E-mode convergence map and its alm (l < lmin and l < 2 removed).
    iter: healpy map2alm iteration count (0 = single-pass, sufficient at NSIDE >= 1024)."""
    ell = np.arange(lmax + 1.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        f = ((ell*(ell + 1.))/((ell + 2.)*(ell - 1)))**0.5
    f[:max(lmin, 2)] = 0.0
    alm = hp.almxfl(hp.map2alm([e1, e1, e2], lmax=lmax, pol=True, iter=iter)[1], f)
    return hp.alm2map(alm, nside=nside, lmax=lmax, pol=False), alm


def to_data_frame(E_map, alm, src, lmax):
    """Production order: permute the E map to the data frame and transform it again (alm unchanged if src is None)."""
    if src is None:
        return E_map, alm
    E_map = E_map[src]
    return E_map, hp.map2alm(E_map, lmax=lmax)


def shear_EB_alm(e1, e2, lmax):
    """E and B alm of a full-sky spin-2 shear map (single-pass healpy analysis): the transform shared by the mass
    maps (ks_E_alm) and the band-limited i3PCF input (bandlimit_sparse)."""
    return hp.map2alm_spin([e1, e2], 2, lmax=lmax)


def ks_E_alm(e1, e2, lmax, lmin, EB=None):
    """E-mode convergence alm of ks_E_map without the map (single-pass spin-2 analysis, as ks_E_map with
    iter=0; identical coefficients).  EB: shear_EB_alm(e1, e2, lmax) if already computed."""
    ell = np.arange(lmax + 1.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        f = ((ell*(ell + 1.))/((ell + 2.)*(ell - 1)))**0.5
    f[:max(lmin, 2)] = 0.0
    return hp.almxfl((shear_EB_alm(e1, e2, lmax) if EB is None else EB)[0], f)


def bandlimit_shear(EB, nside, lmin, lmax):
    """Band-limited shear maps (g1, g2) at nside: E and B alm both kept for lmin <= l <= lmax (top hat, the cuts of
    the mass maps), synthesised as a spin-2 field.  EB: (E, B) alm of any lmax >= lmax (truncated to lmax)."""
    L = hp.Alm.getlmax(len(EB[0]))
    if L < lmax:
        raise ValueError(f'bandlimit_shear: alm lmax {L} < {lmax}')
    f = np.zeros(lmax + 1)
    f[lmin:] = 1.0
    E, B = (hp.almxfl(hp.resize_alm(a, L, L, lmax, lmax) if L > lmax else a, f) for a in EB[:2])
    return hp.alm2map_spin([E, B], nside, 2, lmax)


def bandlimit_sparse(d, nside, lmin, lmax, EB=None):
    """Band-limited i3PCF input of one stored bin {idx_, e1, e2} (stored frame): the full-sky map of
    sparse_shear_input (non-finite pixels zero; mean already removed by the caller if wanted), its E/B analysis
    (or EB, the same transform computed for the mass maps), bandlimit_shear, and the values read back at the stored
    pixels (the footprint mask reapplied: weights unchanged).  Non-finite input pixels stay NaN (weight 0)."""
    idx = np.asarray(d['idx_'])
    good = np.isfinite(d['e1']) & np.isfinite(d['e2'])
    if EB is None:
        e1, e2, _, _ = sparse_shear_input(d, hp.nside2npix(nside), max_bad_frac=1.0)
        EB = shear_EB_alm(e1, e2, lmax)
    g1, g2 = bandlimit_shear(EB, nside, lmin, lmax)
    return dict(idx_=idx, e1=np.where(good, g1[idx], np.nan), e2=np.where(good, g2[idx], np.nan))


def data_frame_alm(alm, lmax, rot, delta_rot=0.0):
    """alm of a simulation-frame field moved to the data frame in harmonic space: the exact equivalent of the
    pixel permutation frame_pixels(nside, rot) (rotation by ROT_ANGLE[rot] in longitude, a_lm -> e^{-i m a} a_lm,
    then for MIRROR theta -> pi - theta, a_lm -> (-1)^(l+m) a_lm).  to_data_frame re-analyses the permuted map
    (map2alm, iter 3) and agrees to ~1e-7 of the largest coefficient (relative power 1e-17)."""
    if rot == 0 and delta_rot == 0:
        return alm
    ang = ROT_ANGLE[rot] + delta_rot
    if ang % 90 or delta_rot:
        raise ValueError('data_frame_alm: only the exact 90-degree rotations (delta_rot = 0)')
    ell, m = hp.Alm.getlm(lmax)
    out = alm * np.exp(-1j * m * np.deg2rad(ang))
    return out * (-1.0) ** (ell + m) if MIRROR[rot] else out


def scalar_alm(kappa, lmax, lmin):
    """alm of a scalar convergence map (e.g. CMB lensing), l < lmin removed."""
    f = np.ones(lmax + 1)
    f[:lmin] = 0.0
    return hp.almxfl(hp.map2alm(kappa, lmax=lmax), f)


def window(lmax, scale_arcmin, kernel='tophat'):
    """Harmonic smoothing window, l = 0..lmax.  tophat: cap of radius scale (production); gaussian: FWHM scale."""
    t = (scale_arcmin/60.)*np.pi/180.
    if kernel == 'gaussian':
        return hp.gauss_beam(t, lmax=lmax)
    ell = np.arange(lmax + 1)       # integer degrees: scipy's eval_legendre is less accurate for float degrees
    A = 1./(2*np.pi*(1. - np.cos(t)))
    B = 2*np.pi/(2.*ell + 1.0)
    W = -B*(eval_legendre(ell + 1, np.cos(t)) - eval_legendre(ell - 1, np.cos(t)))*A     # production arithmetic
    W[0] = 1
    return W


def smoothed_maps(alm, nside, lmax, scales, kernel='tophat'):
    """Generator of the smoothed maps of one field, one per scale."""
    for s in scales:
        yield hp.alm2map(hp.almxfl(alm, window(lmax, s, kernel)), nside=nside, lmax=lmax, pol=False)


# ---------------------------------------------------------------- field combinations
def combinations(n, kind='production'):
    """Field combinations (tuples of field positions).  production: singles, pairs, triples, all (no duplicates);
    singles; pairs (with autos, i <= j); or an explicit list."""
    if not isinstance(kind, str):
        return [tuple(c) for c in kind]
    if kind == 'singles':
        return [(i,) for i in range(n)]
    if kind == 'pairs':
        return list(itertools.combinations_with_replacement(range(n), 2))
    out = [(i,) for i in range(n)] + list(itertools.combinations(range(n), 2))
    if n >= 3:
        out += list(itertools.combinations(range(n), 3))
        if tuple(range(n)) not in out:
            out.append(tuple(range(n)))
    return out


def combined_field(maps, combo):
    """Single map, or the plain sum of the maps (production 'RR2 convention'), float64."""
    f = np.array(maps[combo[0]], dtype=np.float64)
    for c in combo[1:]:
        f += maps[c]
    return f


def combo_key(combo):
    return '_'.join(str(c) for c in combo)


# ---------------------------------------------------------------- statistics
def moments(maps, orders=(2, 3)):
    """Full-sky uncentred moments of one scale: {2: [<k_i k_j>], 3: [<k_i k_j k_k>]} for i <= j <= k (production;
    products built depth first, (k_i k_j) k_k as in production, one partial product per depth in memory)."""
    m = [np.asarray(x, dtype=np.float64) for x in maps]
    out, top = {o: [] for o in orders}, max(orders)

    def walk(c, prod):
        if len(c) in out:
            out[len(c)].append(np.mean(prod))
        if len(c) < top:
            for k in range(c[-1], len(m)):
                walk(c + (k,), prod*m[k])
    for i in range(len(m)):
        walk((i,), m[i])
    return out


def neighbour_table(nside, pixels):
    """(8, n) HEALPix neighbours of the given pixels, -1 where a neighbour does not exist."""
    return hp.get_all_neighbours(nside, pixels)


def local_extrema(field, pixels, nbr):
    """Values of the peaks and minima among `pixels`: strictly above / below all existing neighbours
    (vectorised production find_local_extrema; neighbours outside the mask are compared too)."""
    v = field[pixels]
    nv = field[np.where(nbr >= 0, nbr, 0)]
    none = nbr < 0
    peak = np.all((v > nv) | none, axis=0)
    trough = np.all((v < nv) | none, axis=0)
    return v[peak], v[trough]


MF_PIXELS = ('historical', 'interior', 'interior2')


def minkowski_geometry(mask, pixels='historical'):
    """Pixels of the fast MF estimator and their 4 direct neighbours (W, N, E, S); depends on the mask only.

    pixels = 'historical' (production minkowski_healpy_estats_fast, the default): every pixel whose 4 neighbours exist
             and are in the mask, the pixel itself need NOT be: masked centre pixels (holes, notches) enter V0/V1/V2
             with their Kaiser-Squires leakage value; first derivatives are taken on that set and the second
             derivatives at its edge read a zero first derivative of a neighbour outside it.
             'interior': the centre pixel AND its 4 neighbours in the mask (no masked value enters V0 or V1).
             'interior2': 'interior' pixels whose 4 neighbours are also 'interior' pixels: every first derivative used
             by the second derivatives (V2) is computed from mask values only.
    Returns (ran, nb4) for 'historical' / 'interior' (derivatives and output on the same set) and
    (ran, nb4, dran, dnb4) for 'interior2' (first derivatives on dran, output on ran)."""
    if pixels not in MF_PIXELS:
        raise ValueError(f'minkowski pixels must be one of {MF_PIXELS}, not {pixels!r}')
    mask = np.asarray(mask, bool)
    nside = hp.npix2nside(mask.size)
    p = np.flatnonzero(mask)
    if pixels == 'historical':
        nb = hp.get_all_neighbours(nside, p)
        ran = np.unique(np.concatenate([p, nb[nb >= 0]]))      # superset: mask pixels and their neighbours
    else:
        ran = p
    nb4 = hp.get_all_neighbours(nside, ran)[[1, 3, 5, 7]]
    valid = np.all(nb4 >= 0, axis=0) & np.all(mask[nb4.clip(min=0)], axis=0)
    ran, nb4 = ran[valid], nb4[:, valid]
    if pixels != 'interior2':
        return ran, nb4
    inner = np.zeros(mask.size, bool)
    inner[ran] = True
    keep = np.all(inner[nb4], axis=0)
    return ran[keep], nb4[:, keep], ran, nb4


MF_NORMALISATION = ('mask', 'pixels')


def minkowski_fast(kappa, mask, nu_min=-3.5, nu_max=3.5, n_bins=14, eps=1e-30, geometry=None, pixels='historical',
                   normalisation='mask'):
    """Production minkowski_healpy_estats_fast (float32, unscaled 4-neighbour finite differences, identical results
    with pixels='historical', normalisation='mask'); geometry = minkowski_geometry(mask, pixels) can be reused for all
    maps with that mask (it then defines the pixel set).  The field is standardised by the mean and std of the mask
    pixels (normalisation='mask', production) or of the output pixels themselves ('pixels': V0 is then exactly
    self-standardised, the CCDF of the counted pixels in units of their own rms); V0(nu) is the number of output
    pixels with field >= nu.  Returns (centres, V0, V1, V2)."""
    if normalisation not in MF_NORMALISATION:
        raise ValueError(f'minkowski normalisation must be one of {MF_NORMALISATION}, not {normalisation!r}')
    kappa = np.asarray(kappa, dtype=np.float32)
    finite = np.isfinite(kappa)
    if not finite.all():
        mask, geometry = mask & finite, None
    mask = np.asarray(mask, bool)
    geometry = minkowski_geometry(mask, pixels) if geometry is None else geometry
    ran, nb4 = geometry[:2]
    ref = kappa[mask] if normalisation == 'mask' else kappa[ran]
    mu = np.mean(ref)
    sig = np.std(ref)
    field = ((kappa - mu)/sig).astype(np.float32)
    dran, dnb4 = geometry[2:] if len(geometry) == 4 else geometry[:2]
    d_phi = np.zeros(kappa.size, np.float32)
    d_theta = np.zeros(kappa.size, np.float32)
    d_phi[dran] = -field[dnb4[0]] + field[dnb4[2]]
    d_theta[dran] = -field[dnb4[3]] + field[dnb4[1]]
    d_phi_theta = -d_phi[nb4[3]] + d_phi[nb4[1]]
    d_theta_theta = -d_theta[nb4[3]] + d_theta[nb4[1]]
    d_phi_phi = -d_phi[nb4[0]] + d_phi[nb4[2]]
    dth, dph = d_theta[ran], d_phi[ran]
    g2 = dth**2 + dph**2
    V1_pix = np.sqrt(g2)
    V2_pix = (2.0*dph*d_phi_theta*dth - dph**2*d_theta_theta - dth**2*d_phi_phi)/(g2 + eps)
    f = field[ran]
    centres = np.linspace(nu_min, nu_max, n_bins)
    width = centres[1] - centres[0]
    V0, V1, V2 = (np.zeros(n_bins, np.float32) for _ in range(3))
    for i, t in enumerate(centres):
        V0[i] = np.sum(f >= t)
        sel = (f > t - 0.5*width) & (f <= t + 0.5*width)
        V1[i] = np.sum(V1_pix[sel])
        V2[i] = np.sum(V2_pix[sel])
    return centres, V0, V1, V2


def pdf(values, edges, standardize=False, norm=None):
    """Fraction of the (mask) pixel values per bin, plus [underflow, overflow].  norm = (mean, rms): fixed
    (fiducial) normalisation x = (v - mean)/rms, the same for every map; otherwise standardize: in units of the map's
    own rms around its own mean; else raw values.  Returns (fractions, under_over, map mean, map rms)."""
    v = np.asarray(values, dtype=np.float64)
    mu, sd = v.mean(), v.std()
    if norm is not None:
        x = (v - norm[0])/norm[1]
    else:
        x = (v - mu)/sd if standardize else v
    h = np.histogram(x, bins=edges)[0]
    return h/v.size, np.array([np.sum(x < edges[0]), np.sum(x > edges[-1])])/v.size, mu, sd


def cumulants(values, orders=(2, 3, 4)):
    """Cumulants k_n of the (mask) pixel values from the float64 central moments (k_1 = mean)."""
    v = np.asarray(values, dtype=np.float64)
    mean = v.mean()
    d = v - mean
    nmax = max(orders)
    mu = [1.0, 0.0] + [np.mean(d**n) for n in range(2, nmax + 1)]
    k = [0.0, mean, mu[2]]
    for n in range(3, nmax + 1):   # recursion k_n = mu_n - sum_{m=2}^{n-2} C(n-1, m-1) k_m mu_{n-m} (central moments)
        k.append(mu[n] - sum(comb(n - 1, m - 1)*k[m]*mu[n - m] for m in range(2, n - 1)))
    return np.array([k[n] for n in orders])



# ---------------------------------------------------------------- bin edges for extrema (production algorithm)
def equal_width_edges(values, nbins=14, min_per_bin=100, fine_factor=5):
    """Production choose_equal_width_range_fast (prefer='widest'): widest contiguous equal-width window, split into
    nbins bins, every bin with >= min_per_bin values."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    v0, v1 = values.min(), values.max()
    fine_edges = np.linspace(v0, v1, nbins*fine_factor + 1)
    counts = np.histogram(values, bins=fine_edges)[0]
    return edges_from_fine_counts(fine_edges, counts, nbins, min_per_bin, fine_factor)


def edges_from_fine_counts(fine_edges, counts, nbins=14, min_per_bin=100, fine_factor=5):
    """Window search of equal_width_edges on a fine histogram (nbins*fine_factor bins spanning [min, max] of the
    values): lets the edges be built from histograms accumulated over many maps without holding all values."""
    nfine = nbins*fine_factor
    best = None
    for k in range(fine_factor, 0, -1):
        n = nbins*k
        for a in range(0, nfine - n + 1):
            coarse = counts[a:a + n].reshape(nbins, k).sum(axis=1)
            if coarse.min() < min_per_bin:
                continue
            score = (fine_edges[a + n] - fine_edges[a], coarse.sum())
            if best is None or score > best[:2]:
                best = (score[0], score[1], fine_edges[a], fine_edges[a + n])
    if best is None:
        raise ValueError(f'no range with {nbins} bins and >= {min_per_bin} counts per bin')
    return np.linspace(best[2], best[3], nbins + 1)


def pooled_extrema_edges(values, n_maps, nbins=14, min_per_map=100, fine_factor=5):
    """Fixed extrema bin edges from the heights pooled over n_maps maps (several simulations and rotations): the
    production algorithm with the per-map criterion kept, i.e. >= min_per_map extrema per bin on average
    (min_per_bin = min_per_map * n_maps on the pooled sample).  For many maps use edges_from_fine_counts on
    accumulated fine histograms (build_reference.py), which gives the same edges."""
    return equal_width_edges(values, nbins=nbins, min_per_bin=min_per_map*n_maps, fine_factor=fine_factor)


def load_product(path):
    """Configuration product (extrema edges, PDF normalisation): .npz of named arrays, or a legacy pickled dict
    .npy (production bin_edges.npy).  Returns {key: array}."""
    if str(path).endswith('.npz'):
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    return dict(np.load(path, allow_pickle=True).item())
