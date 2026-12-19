#!/usr/bin/env python3
"""Unit tests of the Minkowski pixel sets (statistics.minkowski.pixels; 2026-12-19).  Run: python test_mf_pixels.py
(PYTHONPATH = the repository root; ~30 s at NSIDE 256).

1. pixels='historical' (default) == the pre-2026-12-19 minkowski_geometry / minkowski_fast bit for bit.
2. V0 == the complementary CDF N(field >= nu) of the identical pixels, thresholds and float32 normalisation, exactly,
   for every pixel set (masked and full sky).
3. Geometry: 'historical' contains masked centre pixels when the mask has holes; 'interior' = mask pixels with their
   4 neighbours in the mask; 'interior2' = 'interior' pixels whose 4 neighbours are 'interior'; full sky: historical ==
   interior (all pixels but the 24 without a W/N/E/S neighbour), interior2 a few more.
4. Locality: changing the field outside the mask leaves 'interior' V0, V1 and 'interior2' V0, V1, V2 unchanged
   (the mask mean / std are unchanged), while 'historical' V0 changes.
5. Configuration hash: pixels absent == 'historical' and normalisation absent == 'mask' (historical hashes
   unchanged), 'interior' / 'pixels' differ, an unknown value raises.
2b. normalisation='pixels': V0 == the CCDF of the counted pixels in units of their own mean / rms, exactly.
"""
import json
import sys
from pathlib import Path

import healpy as hp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from LSS_forward_model import summary_statistics as ss  # noqa: E402

OK = []


def check(name, cond, info=''):
    OK.append(bool(cond))
    print(('PASS ' if cond else 'FAIL ') + name, info, flush=True)


def geometry_v0(mask):
    """minkowski_geometry before 2026-12-19 (verbatim)."""
    nside = hp.npix2nside(mask.size)
    p = np.flatnonzero(mask)
    nb = hp.get_all_neighbours(nside, p)
    ran = np.unique(np.concatenate([p, nb[nb >= 0]]))
    nb4 = hp.get_all_neighbours(nside, ran)[[1, 3, 5, 7]]
    valid = np.all(nb4 >= 0, axis=0) & np.all(mask[nb4.clip(min=0)], axis=0)
    return ran[valid], nb4[:, valid]


def fast_v0(kappa, mask, nu_min=-3.5, nu_max=3.5, n_bins=14, eps=1e-30):
    """minkowski_fast before 2026-12-19 (verbatim)."""
    kappa = np.asarray(kappa, dtype=np.float32)
    mu = np.mean(kappa[mask])
    sig = np.std(kappa[mask])
    field = ((kappa - mu)/sig).astype(np.float32)
    ran, nb4 = geometry_v0(mask)
    d_phi = np.zeros(kappa.size, np.float32)
    d_theta = np.zeros(kappa.size, np.float32)
    d_phi[ran] = -field[nb4[0]] + field[nb4[2]]
    d_theta[ran] = -field[nb4[3]] + field[nb4[1]]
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


def test_maps(nside=256, seed=1):
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    ell = np.arange(3*nside)
    cl = 1.0/(ell + 10.0)**1.5
    kappa = hp.smoothing(hp.synfast(cl, nside), fwhm=np.radians(0.5)).astype(np.float32)
    th, ph = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    mask = (th > np.radians(60)) & (th < np.radians(120)) & (ph < np.radians(140))
    holes = rng.choice(np.flatnonzero(mask), 400, replace=False)   # single-pixel and small holes (stars)
    mask[holes] = False
    for h in holes[:100]:
        mask[hp.get_all_neighbours(nside, h)] = False
    return kappa, mask


def main():
    kappa, mask = test_maps()
    full = np.ones(mask.size, bool)

    # 1. historical == previous implementation
    g_old, g_new = geometry_v0(mask), ss.minkowski_geometry(mask)
    check('historical geometry == previous', all(np.array_equal(a, b) for a, b in zip(g_old, g_new)))
    for m, nm in ((mask, 'mask'), (full, 'full sky')):
        a, b = fast_v0(kappa, m), ss.minkowski_fast(kappa, m)
        c = ss.minkowski_fast(kappa, m, geometry=ss.minkowski_geometry(m, 'historical'))
        check(f'historical minkowski_fast == previous ({nm})',
              all(np.array_equal(x, y) for x, y in zip(a, b)) and all(np.array_equal(x, y) for x, y in zip(a, c)))

    # 2. V0 == CCDF on identical pixels / thresholds / normalisation
    for m, nm in ((mask, 'mask'), (full, 'full sky')):
        k = np.asarray(kappa, np.float32)
        field = ((k - np.mean(k[m]))/np.std(k[m])).astype(np.float32)
        for p in ss.MF_PIXELS:
            g = ss.minkowski_geometry(m, p)
            nu, V0, _, _ = ss.minkowski_fast(kappa, m, geometry=g)
            f = field[g[0]]
            ccdf = np.array([np.count_nonzero(f >= np.float32(t)) for t in nu], np.float32)
            xs = np.sort(f)
            ccdf2 = (xs.size - np.searchsorted(xs, nu.astype(np.float32), side='left')).astype(np.float32)
            check(f'V0 == CCDF exactly ({p}, {nm})', np.array_equal(V0, ccdf) and np.array_equal(V0, ccdf2),
                  f'n = {g[0].size}')

    # 2b. normalisation='pixels': exactly self-standardised CCDF of the counted pixels; = minkowski_fast with the mask
    #     replaced by the counted set
    for p in ss.MF_PIXELS:
        g = ss.minkowski_geometry(mask, p)
        nu, V0, V1, V2 = ss.minkowski_fast(kappa, mask, geometry=g, normalisation='pixels')
        k = np.asarray(kappa, np.float32)
        ref = k[g[0]]
        f = ((k - np.mean(ref))/np.std(ref)).astype(np.float32)[g[0]]
        ccdf = np.array([np.count_nonzero(f >= np.float32(t)) for t in nu], np.float32)
        mp = np.zeros(mask.size, bool)
        mp[g[0]] = True
        alt = ss.minkowski_fast(kappa, mp, geometry=g)
        check(f"normalisation='pixels': V0 == own-rms CCDF of the counted pixels ({p})", np.array_equal(V0, ccdf) and
              all(np.array_equal(x, y) for x, y in zip((V0, V1, V2), alt[1:])))
    a, b = ss.minkowski_fast(kappa, mask), ss.minkowski_fast(kappa, mask, normalisation='mask')
    check("normalisation='mask' is the default", all(np.array_equal(x, y) for x, y in zip(a, b)))

    # 3. geometry properties
    nside = hp.npix2nside(mask.size)
    G = {p: ss.minkowski_geometry(mask, p) for p in ss.MF_PIXELS}
    out_hist = np.sum(~mask[G['historical'][0]])
    check('historical contains masked centre pixels (holes)', out_hist > 0, f'{out_hist} of {G["historical"][0].size}')
    p = np.flatnonzero(mask)
    nb4 = hp.get_all_neighbours(nside, p)[[1, 3, 5, 7]]
    ref = p[np.all(nb4 >= 0, 0) & np.all(mask[nb4.clip(min=0)], 0)]
    check('interior == mask pixels with 4 mask neighbours', np.array_equal(G['interior'][0], ref) and
          np.all(mask[G['interior'][0]]))
    inner = np.zeros(mask.size, bool)
    inner[ref] = True
    ref2 = ref[np.all(inner[hp.get_all_neighbours(nside, ref)[[1, 3, 5, 7]]], 0)]
    check('interior2 == interior pixels with 4 interior neighbours', np.array_equal(G['interior2'][0], ref2) and
          np.array_equal(G['interior2'][2], ref))
    check('historical (mask part) == interior', np.array_equal(G['historical'][0][mask[G['historical'][0]]], ref))
    Gf = [ss.minkowski_geometry(full, p)[0] for p in ss.MF_PIXELS]
    check('full sky: historical == interior; interior2 drops only pixels next to the 24 HEALPix pixels without a '
          'W/N/E/S neighbour', np.array_equal(Gf[0], Gf[1]) and Gf[0].size == full.size - 24 and
          full.size - Gf[2].size <= 24*5, f'{full.size - Gf[0].size}, {full.size - Gf[2].size} dropped')

    # 4. locality: values outside the mask
    k2 = kappa.copy()
    k2[~mask] = 50*np.std(kappa[mask])*np.random.default_rng(3).standard_normal(np.sum(~mask)).astype(np.float32)
    r = {p: (ss.minkowski_fast(kappa, mask, pixels=p), ss.minkowski_fast(k2, mask, pixels=p)) for p in ss.MF_PIXELS}
    check('interior: V0, V1 independent of masked values', all(np.array_equal(r['interior'][0][i], r['interior'][1][i])
                                                               for i in (1, 2)))
    check('interior2: V0, V1, V2 independent of masked values',
          all(np.array_equal(r['interior2'][0][i], r['interior2'][1][i]) for i in (1, 2, 3)))
    check('historical: V0 depends on masked values', not np.array_equal(r['historical'][0][1], r['historical'][1][1]))

    # 5. configuration hash
    import measure_mocks as mm
    cfg = json.loads((HERE.parent/'config/measure.json').read_text())
    s = 'BFD'
    names = cfg['sets'][s]['fields']

    def h(c):
        return mm.sha(json.dumps(mm.stat_config(c, s, names, 'minkowski'), sort_keys=True))
    base = json.loads(json.dumps(cfg))
    base['statistics']['minkowski'].pop('pixels', None)
    hist = json.loads(json.dumps(base))
    hist['statistics']['minkowski']['pixels'] = 'historical'
    inter = json.loads(json.dumps(base))
    inter['statistics']['minkowski']['pixels'] = 'interior'
    check('hash: absent == historical', h(base) == h(hist))
    nm = json.loads(json.dumps(hist))
    nm['statistics']['minkowski']['normalisation'] = 'mask'
    check("hash: normalisation 'mask' == absent", h(base) == h(nm))
    nm['statistics']['minkowski']['normalisation'] = 'pixels'
    check("hash: normalisation 'pixels' differs", h(base) != h(nm))
    check('mf_pixel_set default (historical, mask)', mm.mf_pixel_set(base['statistics']['minkowski']) == ('historical', 'mask'))
    check('hash: interior differs', h(base) != h(inter))
    bad = json.loads(json.dumps(base))
    bad['statistics']['minkowski']['pixels'] = 'nonsense'
    try:
        h(bad)
        check('hash: unknown pixels value raises', False)
    except ValueError:
        check('hash: unknown pixels value raises', True)

    print(f'{sum(OK)}/{len(OK)} passed')
    return all(OK)


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
