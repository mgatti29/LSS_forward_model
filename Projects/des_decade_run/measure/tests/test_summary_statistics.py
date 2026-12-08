#!/usr/bin/env python3
"""Unit tests of LSS_forward_model.summary_statistics (run: python test_summary_statistics.py; ~2 min at NSIDE 256-1024).
Comparisons with the 2026-04/05 production scripts run when they are found (LFM_RR2_DIR, default ../../../RR2);
otherwise they are skipped and independent checks (brute-force extrema, direct moments, edge properties) still run.

1. frame_pixels is a permutation and equals the pull indices of the production unrotate_map (rot 0-3).
2. local_extrema (vectorised) == production find_local_extrema loop (neighbour table file convention) on a random map.
3. minkowski_fast restricted to candidate pixels == production minkowski_healpy_estats_fast (full sky) bit for bit.
4. cumulants: exact central-moment relations (k3 = mu3, k4 = mu4 - 3 mu2^2, k5 = mu5 - 10 mu3 mu2,
   k6 = mu6 - 15 mu4 mu2 - 10 mu3^2 + 30 mu2^3), additivity for independent samples, Gaussian field k3, k4 ~ 0.
5. pdf: fractions + under/overflow = 1, standardised Gaussian field matches the normal distribution, fixed
   (fiducial) normalisation = raw pdf in transformed edges.
6. moments: equal to the production compute_moments on the same maps.
7. extrema edges: equal_width_edges == production choose_equal_width_range_fast; pooled edges from accumulated
   fine histograms == pooled edges from all values.
8. sparse_shear_input (input step of the CPU and GPU drivers): finite inputs == the previous construction bit for bit
   (sparse_to_map, mask = idx_, weighted mean); non-finite stored pixels zeroed and masked (= the historical
   NaN -> 0, mask e != 0 convention), excluded from the mean; too many non-finite pixels raise.
"""
import sys
import types
import importlib.util
from pathlib import Path

import numpy as np
import healpy as hp
from scipy.stats import norm

from LSS_forward_model import summary_statistics as ss

import os

# production measurement scripts of the 2026-04/05 campaign (Projects/RR2/run_measurements_DES_DECADE*.py; kept in the
# NERSC working copy, not in git).  Without them the comparisons with production are skipped and replaced by
# independent checks where possible.
RR2 = Path(os.environ.get('LFM_RR2_DIR', Path(__file__).resolve().parents[3]/'RR2'))
OK, SKIPPED = [], []


def check(name, cond, info=''):
    OK.append(bool(cond))
    print(('PASS ' if cond else 'FAIL ') + name, info, flush=True)


def skip(name, why):
    SKIPPED.append(name)
    print('SKIP ' + name, why, flush=True)


def production(name):
    if not (RR2/f'{name}.py').exists():
        return None
    for mod in ('pywph', 'frogress'):
        sys.modules.setdefault(mod, types.ModuleType(mod))
    mpi = types.ModuleType('mpi4py')
    mpi.MPI = None
    sys.modules.setdefault('mpi4py', mpi)
    np.int = int
    spec = importlib.util.spec_from_file_location(name, RR2/f'{name}.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def gaussian_map(nside, seed, lmax=None):
    lmax = lmax or 2*nside
    ell = np.arange(lmax + 1)
    cl = 1e-9*(ell + 10.)**-1.2
    np.random.seed(seed)
    return hp.synfast(cl, nside, lmax=lmax)


def main():
    P = production('run_measurements_DES_DECADE_peaks')
    M = production('run_measurements_DES_DECADE_minkowski')
    nside = 1024
    npix = hp.nside2npix(nside)
    probe = np.random.default_rng(1).normal(size=npix)
    for r in range(4):
        src = ss.frame_pixels(nside, r)
        check(f'frame_pixels rot {r} permutation', np.array_equal(np.sort(src), np.arange(npix)))
        if P is not None:
            check(f'frame_pixels rot {r} == unrotate_map', np.array_equal(probe[src], P.unrotate_map(probe, nside, rotx=r)))
        else:
            skip(f'frame_pixels rot {r} == unrotate_map', f'(no production scripts in {RR2}; frames: test_known_shear_frames.py)')

    # footprint-like mask: a band with holes, field = smoothed Gaussian map
    nside = 512
    npix = hp.nside2npix(nside)
    theta, phi = hp.pix2ang(nside, np.arange(npix))
    rng = np.random.default_rng(2)
    mask = (theta > 1.9) & (theta < 2.4) & (phi < 3.0) & (rng.random(npix) > 0.02)
    field = gaussian_map(nside, 3)
    pix = np.flatnonzero(mask)
    p_new, t_new = ss.local_extrema(field, pix, ss.neighbour_table(nside, pix))
    nbr = hp.get_all_neighbours(nside, np.arange(npix)).T
    if P is not None:
        ip, im = P.find_local_extrema(field, P.get_valid_neighbours(nbr), mask=mask)
        check('local_extrema == production loop', np.array_equal(np.sort(p_new), np.sort(field[ip])) and
              np.array_equal(np.sort(t_new), np.sort(field[im])), f'{p_new.size} peaks, {t_new.size} minima')
    nb = nbr[pix]                       # independent definition: strictly above / below every existing neighbour
    val = np.where(nb >= 0, field[np.maximum(nb, 0)], np.nan)
    above = np.all((field[pix][:, None] > val) | np.isnan(val), axis=1)
    below = np.all((field[pix][:, None] < val) | np.isnan(val), axis=1)
    check('local_extrema == brute-force neighbour comparison', np.array_equal(np.sort(p_new), np.sort(field[pix][above])) and
          np.array_equal(np.sort(t_new), np.sort(field[pix][below])))

    for f, name in ((field, 'gaussian'), (field + 0.5*field**2/field.std(), 'skewed')):
        new = ss.minkowski_fast(f, mask)
        if M is None:
            skip(f'minkowski_fast == production ({name})', f'(no production scripts in {RR2})')
            check(f'minkowski_fast V0 decreasing in nu, finite ({name})', np.all(np.diff(new[1]) <= 0) and
                  all(np.all(np.isfinite(a)) for a in new))
            continue
        old = M.minkowski_healpy_estats_fast(f, mask=mask, n_bins=14, nu_min=-3.5, nu_max=3.5)
        check(f'minkowski_fast == production ({name})', all(np.array_equal(a, b) for a, b in zip(new, old)))

    # cumulants
    x = rng.gamma(2.0, size=2_000_000)
    d = x - x.mean()
    mu = {n: np.mean(d**n) for n in range(2, 7)}
    k = ss.cumulants(x, (1, 2, 3, 4, 5, 6))
    ref = [x.mean(), mu[2], mu[3], mu[4] - 3*mu[2]**2, mu[5] - 10*mu[3]*mu[2],
           mu[6] - 15*mu[4]*mu[2] - 10*mu[3]**2 + 30*mu[2]**3]
    check('cumulants == closed forms (orders 1-6)', np.allclose(k, ref, rtol=1e-12, atol=0), str(k))
    check('gamma(2) cumulants ~ 2 (n-1)! (orders 2-5; k6 sampling noise ~5%)', np.allclose(k[1:5], [2, 4, 12, 48], rtol=0.05), str(k[1:]))
    y = rng.normal(size=x.size)*0.7
    kx, ky, ks = ss.cumulants(x), ss.cumulants(y), ss.cumulants(x + y)
    check('cumulants additive for independent samples', np.allclose(ks, kx + ky, rtol=0.02, atol=0.02), str(ks - kx - ky))
    g = gaussian_map(nside, 4)
    kg = ss.cumulants(g[pix])
    check('Gaussian field: k3/k2^1.5, k4/k2^2 ~ 0', abs(kg[1]/kg[0]**1.5) < 0.05 and abs(kg[2]/kg[0]**2) < 0.1,
          f'{kg[1]/kg[0]**1.5:.4f} {kg[2]/kg[0]**2:.4f}')

    # pdf
    edges = np.linspace(-4, 4, 21)
    fr, uo, m0, s0 = ss.pdf(g[pix], edges, standardize=True)
    check('pdf fractions + under/overflow = 1', abs(fr.sum() + uo.sum() - 1) < 1e-12)
    expect = np.diff(norm.cdf(edges))
    check('standardised Gaussian field pdf ~ normal', np.max(np.abs(fr - expect)) < 0.01, f'max |diff| {np.max(np.abs(fr - expect)):.4f}')
    fr2 = ss.pdf(g[pix], edges*s0 + m0, standardize=False)[0]
    check('raw pdf in equivalent edges == standardised pdf', np.allclose(fr, fr2, atol=2/pix.size))
    # fixed (fiducial) normalisation: x = (v - mean_ref)/rms_ref, the same transform for every map
    mref, sref = 0.3*s0, 1.7*s0
    fr3, uo3, m3_, s3_ = ss.pdf(g[pix], edges, norm=(mref, sref))
    fr4, uo4 = ss.pdf(g[pix], edges*sref + mref)[:2]
    check('fiducial-normalised pdf == raw pdf in edges*rms_ref + mean_ref; map mean/rms reported',
          np.allclose(fr3, fr4, atol=2/pix.size) and np.allclose(uo3, uo4, atol=2/pix.size) and m3_ == m0 and s3_ == s0)
    check('fiducial normalisation ignores standardize flag', np.array_equal(ss.pdf(g[pix], edges, True, norm=(mref, sref))[0], fr3))

    # extrema edges: production algorithm, pooled maps, histogram accumulation
    rng = np.random.default_rng(5)
    vals = np.concatenate([rng.normal(0, 1, 30000), rng.gamma(2, 1.5, 3000)])
    ew = ss.equal_width_edges(vals)
    if P is not None:
        pe = P.choose_equal_width_range_fast(vals, nbins=14, min_per_bin=100, fine_factor=5, prefer='widest')
        check('equal_width_edges == production choose_equal_width_range_fast', np.array_equal(ew, pe))
    else:
        skip('equal_width_edges == production choose_equal_width_range_fast', f'(no production scripts in {RR2})')
    check('equal_width_edges: 14 equal bins, each >= 100 values', len(ew) == 15 and np.allclose(np.diff(ew), np.diff(ew)[0])
          and np.histogram(vals, ew)[0].min() >= 100)
    check('pooled_extrema_edges(n_maps=1) == equal_width_edges', np.array_equal(ss.pooled_extrema_edges(vals, 1), ss.equal_width_edges(vals)))
    parts = [rng.normal(0, 1, 20000) + 0.2*rng.standard_t(3, 20000) for _ in range(6)]
    allv = np.concatenate(parts)
    fine = np.linspace(allv.min(), allv.max(), 71)
    counts = sum(np.histogram(p, bins=fine)[0] for p in parts)
    check('edges from accumulated fine histograms == pooled edges (6 maps)',
          np.array_equal(ss.edges_from_fine_counts(fine, counts, 14, 600, 5), ss.pooled_extrema_edges(allv, 6)))

    # moments
    maps = [gaussian_map(nside, 10 + i) for i in range(4)]
    smaps = [np.array([m, 2*m]) for m in maps]
    new = [ss.moments([s[j] for s in smaps]) for j in range(2)]
    n2 = np.array([new[j][2][i] for i in range(10) for j in range(2)])
    n3 = np.array([new[j][3][i] for i in range(20) for j in range(2)])
    import itertools
    d2 = np.array([np.mean(smaps[a][j]*smaps[b][j]) for a, b in itertools.combinations_with_replacement(range(4), 2) for j in range(2)])
    check('moments == direct full-sky means (order 2)', np.allclose(n2, d2, rtol=1e-12, atol=0))
    if P is not None:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            sm = {}
            for i, a in enumerate(smaps):
                np.save(os.path.join(tmp, f'{i}.npy'), a)
                sm[i] = {'E': os.path.join(tmp, f'{i}.npy')}
            m2, m3 = P.compute_moments(sm)
        check('moments == production compute_moments', np.array_equal(n2, m2) and np.array_equal(n3, m3),
              f'max rel {np.max(np.abs(n2/m2 - 1)):.2e} {np.max(np.abs(n3/m3 - 1)):.2e}')
    else:
        skip('moments == production compute_moments', f'(no production scripts in {RR2})')
    # 8. shared input step
    rng = np.random.default_rng(8)
    npix8 = hp.nside2npix(64)
    idx = np.sort(rng.choice(npix8, 5000, replace=False))
    d = dict(idx_=idx, e1=rng.normal(0, .3, idx.size), e2=rng.normal(0, .3, idx.size))
    w = rng.uniform(.5, 2, idx.size)
    e1, e2, mk, info = ss.sparse_shear_input(d, npix8, w)
    mu = (np.sum(w*d['e1'], dtype=np.float64)/np.sum(w), np.sum(w*d['e2'], dtype=np.float64)/np.sum(w))
    ref1, ref2 = ss.sparse_to_map(idx, d['e1'] - mu[0], npix8), ss.sparse_to_map(idx, d['e2'] - mu[1], npix8)
    check('sparse_shear_input == sparse_to_map + idx_ mask + weighted mean (finite)',
          np.array_equal(e1, ref1) and np.array_equal(e2, ref2) and np.array_equal(np.flatnonzero(mk), idx)
          and info['n_nonfinite'] == 0 and np.array_equal(info['mean'], mu))
    bad = rng.choice(idx.size, 4, replace=False)
    d['e1'][bad[:2]], d['e2'][bad[2:]] = np.nan, np.inf
    e1, e2, mk, info = ss.sparse_shear_input(d, npix8, w)
    good = np.ones(idx.size, bool)
    good[bad] = False
    mu = (np.sum(w[good]*d['e1'][good])/np.sum(w[good]), np.sum(w[good]*d['e2'][good])/np.sum(w[good]))
    hist = ss.sparse_to_map(idx[good], d['e2'][good] - mu[1], npix8) != 0      # historical: NaN -> 0, mask e2 != 0
    check('non-finite stored pixels zeroed, masked (= historical convention) and excluded from the mean',
          info['n_nonfinite'] == 4 and np.array_equal(mk, hist) and np.all(e1[idx[bad]] == 0) and np.all(e2[idx[bad]] == 0)
          and np.allclose(info['mean'], mu, rtol=1e-14, atol=0))
    try:
        ss.sparse_shear_input(d, npix8, w, max_bad_frac=1e-4)
        check('more non-finite pixels than max_bad_frac raise', False)
    except ValueError:
        check('more non-finite pixels than max_bad_frac raise', True)
    # 9. band-limited spin-2 shear (i3PCF input): E and B kept for lmin <= l <= lmax, read back on the stored pixels
    ns, L = 128, 256
    npx = hp.nside2npix(ns)
    ell = np.arange(L + 1)
    clE, clB = 1e-9*(ell + 10.)**-1.2, 0.5e-9*(ell + 10.)**-1.2
    np.random.seed(9)
    E, B = (hp.synalm(c, lmax=L) for c in (clE, clB))
    f_in = ((ell >= 30) & (ell <= 150)).astype(float)
    g1, g2 = hp.alm2map_spin([hp.almxfl(E, f_in), hp.almxfl(B, f_in)], ns, 2, L)      # band-limited E+B field
    full = dict(idx_=np.arange(npx), e1=g1, e2=g2)
    o = ss.bandlimit_sparse(full, ns, 20, 200)
    err = np.sqrt(np.mean((o['e1'] - g1)**2 + (o['e2'] - g2)**2)/np.mean(g1**2 + g2**2))
    check('bandlimit_sparse: in-band full-sky E+B field passes unchanged (single-pass analysis)', err < 2e-3, f'rel rms {err:.1e}')
    g1w, g2w = hp.alm2map_spin([E, B], ns, 2, L)                                     # full-band field
    o = ss.bandlimit_sparse(dict(idx_=np.arange(npx), e1=g1w, e2=g2w), ns, 30, 150)
    Eo, Bo = ss.shear_EB_alm(o['e1'], o['e2'], L)
    pe, pb = hp.alm2cl(Eo), hp.alm2cl(Bo)
    out_band = (ell < 30) | (ell > 150)
    keep = np.allclose(pe[~out_band], hp.alm2cl(E)[~out_band], rtol=5e-3) and np.allclose(pb[~out_band], hp.alm2cl(B)[~out_band], rtol=5e-3)
    leak = max(pe[out_band][2:].max()/pe[~out_band].max(), pb[out_band][2:].max()/pb[~out_band].max())
    check('bandlimit_sparse: E and B both kept in band, removed outside', keep and leak < 1e-4, f'leak {leak:.1e}')
    idx = np.sort(rng.choice(npx, npx//3, replace=False))
    d = dict(idx_=idx, e1=g1w[idx].copy(), e2=g2w[idx].copy())
    d['e1'][:3] = np.nan
    o1 = ss.bandlimit_sparse(d, ns, 30, 150)
    m1, m2, _, _ = ss.sparse_shear_input(d, npx, max_bad_frac=1.0)
    o2 = ss.bandlimit_sparse(d, ns, 30, 150, EB=ss.shear_EB_alm(m1, m2, 150))    # mass-map transform reused (same lmax)
    o3 = ss.bandlimit_sparse(d, ns, 30, 150, EB=ss.shear_EB_alm(m1, m2, 200))    # larger alm lmax, truncated
    d3 = np.nanmax(np.abs(o3['e1'] - o1['e1']) + np.abs(o3['e2'] - o1['e2']))/np.nanmax(np.abs(o1['e1']))
    check('bandlimit_sparse: reused E/B alm == own analysis (bitwise; lmax > band: round-off); idx_ kept; non-finite pixels stay NaN',
          np.array_equal(o1['e1'], o2['e1'], equal_nan=True) and np.array_equal(o1['e2'], o2['e2'], equal_nan=True) and d3 < 1e-12
          and np.array_equal(o1['idx_'], idx) and np.all(np.isnan(o1['e1'][:3])) and np.all(np.isnan(o1['e2'][:3]))
          and np.all(np.isfinite(o1['e1'][3:])))
    worst = 0.0
    for r in range(1, 4):                            # band limit in the stored frame == in the data frame
        src = ss.frame_pixels(ns, r)
        sg = -1.0 if ss.MIRROR[r] else 1.0
        a = ss.bandlimit_sparse(dict(idx_=np.arange(npx), e1=g1w, e2=g2w), ns, 30, 150)
        b = ss.bandlimit_sparse(dict(idx_=np.arange(npx), e1=g1w[src], e2=sg*g2w[src]), ns, 30, 150)
        worst = max(worst, np.sqrt(np.mean((a['e1'][src] - b['e1'])**2 + (sg*a['e2'][src] - b['e2'])**2)/np.mean(b['e1']**2 + b['e2']**2)))
    check('bandlimit_sparse commutes with the frame permutation + e2 mirror (rot 1-3)', worst < 2e-3, f'rel rms {worst:.1e}')
    print(f'{sum(OK)}/{len(OK)} passed, {len(SKIPPED)} skipped (production comparisons need LFM_RR2_DIR)')
    sys.exit(0 if all(OK) else 1)


if __name__ == '__main__':
    main()
