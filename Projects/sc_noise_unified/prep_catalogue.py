"""Cache the catalogue-dependent quantities of the unified SC noise normalisation (per sample, bin, rotation):
mask pixels, exact expected pixel noise moments m1 = E|n|^2, m2 = E|n|^4 under random rotations, lambda (expected
counts), N.  BFD: count estimator on the N3 catalogue (catalogue frame) + the row projection simulation -> catalogue
pixels for the density modulation.
usage: prep_catalogue.py SAMPLE [ROT ...]"""
import json
import sys
import time

import healpy as hp
import numpy as np

sys.path.insert(0, '/pscratch/sd/m/mgatti/lfm_push_20261205')
sys.path.insert(0, '/global/u2/m/mgatti/LSS_forward_model/Projects/sc_noise_unified')
from LSS_forward_model.maps import convert_to_pix_coord, rotate_and_rebin
from LSS_forward_model.source_clustering import fracdet_map, expected_counts_map
from LSS_forward_model.bfd_utils import logPqr, stripMuPqr, splitPqr, packPqr
import scnu

NSIDE = 1024
NPIX = hp.nside2npix(NSIDE)
STAGE = '/global/cfs/cdirs/m5099/des_decade_run_inputs'
OUT = '/pscratch/sd/m/mgatti/sc_noise_unified/cache'
sample = sys.argv[1]
rots = [int(r) for r in sys.argv[2:]] or [0]
t0 = time.time()
cats = np.load(f'{STAGE}/cat_{sample}.npy' if sample != 'BFD' else f'{STAGE}/cat_BFD_N3.npy', allow_pickle=True).item()
print('loaded', sample, time.time() - t0, flush=True)


def bfd_q_abs2(cat):
    """|q|^2 of every row (galaxies and selection pseudo-rows), unrotated, prepared as make_bfd_map_count."""
    sel = np.asarray(cat['selection_term'])
    real = sel == 0
    q2 = np.zeros(len(sel))
    fin = np.ones(len(sel), bool)
    p = stripMuPqr(logPqr(np.asarray(cat['pqr10_prelog'][real]).copy()))
    q2[real] = p[:, 1] ** 2 + p[:, 2] ** 2
    fin[real] = np.all(np.isfinite(p), axis=1)
    del p
    ps = np.asarray(cat['pqr'][~real]).copy()
    ps[:, 0] = np.exp(ps[:, 0])
    P, Q, R = splitPqr(ps)
    R = R + Q[..., :, None] * Q[..., None, :]
    Q = Q * P[..., None]
    R = R * P[..., None, None]
    ps = logPqr(packPqr(P, Q, R, axis=-1))
    q2[~real] = ps[:, 1] ** 2 + ps[:, 2] ** 2
    fin[~real] = np.all(np.isfinite(ps), axis=1)
    return q2, real, fin


if sample == 'BFD':
    meta = json.load(open(f'{STAGE}/meta_BFD_N3.json'))
    masks = np.load(f'{STAGE}/mask_BFD_N3.npz')
    for t in sorted(cats):
        cat = cats[t]
        q2, real, fin = bfd_q_abs2(cat)
        ra, dec = np.asarray(cat['ra'])[fin], np.asarray(cat['dec'])[fin]
        pc = convert_to_pix_coord(ra, dec, nside=NSIDE)
        N = np.bincount(pc, weights=real[fin].astype(float), minlength=NPIX)
        V2 = np.bincount(pc, weights=q2[fin], minlength=NPIX)
        V4 = np.bincount(pc, weights=q2[fin] ** 2, minlength=NPIX)
        Rb = np.array(meta['bins'][str(t)]['Rbar_code_sign'])
        mom = scnu.bfd_moments(N, V2, V4, Rb, nmin=3)
        idx = np.flatnonzero(mom['mask'])
        lam = np.zeros(NPIX)
        lam[masks[f'pix_{t}']] = masks[f'lam_{t}']
        assert np.array_equal(np.sort(masks[f'pix_{t}']), idx), 'mask differs from the N3 mask'
        hi = convert_to_pix_coord(ra, dec, nside=2 * NSIDE)
        for rot in rots:
            psim = rotate_and_rebin(hi, NSIDE, rot, delta_=0)
            key = pc.astype(np.int64) * NPIX + psim
            u, cnt = np.unique(key, return_counts=True)
            np.savez(f'{OUT}/BFD_bin{t}_rot{rot}.npz', idx=idx, m1=mom['m1'][idx], m2=mom['m2'][idx],
                     lam=lam[idx], N=N[idx], pair_cat=(u // NPIX).astype(np.int32),
                     pair_sim=(u % NPIX).astype(np.int32), pair_cnt=cnt.astype(np.int32),
                     alpha_kappa=np.array(scnu.bfd_anisotropy(Rb)))
        print('bin', t, 'pixels', len(idx), 'mean m1', mom['m1'][idx].mean(), time.time() - t0, flush=True)
        del q2, real, fin, ra, dec, pc, hi
else:
    for rot in rots:
        fracdet = fracdet_map(cats, NSIDE, rot=rot, delta_rot=0.)
        for t in sorted(cats):
            c = cats[t]
            pix = rotate_and_rebin(convert_to_pix_coord(c['ra'], c['dec'], nside=2 * NSIDE), NSIDE, rot, delta_=0)
            mom = scnu.weighted_moments(pix, np.asarray(c['w'], float), np.asarray(c['e1'], float),
                                        np.asarray(c['e2'], float), NPIX)
            lam = expected_counts_map(pix, NSIDE, fracdet)
            idx = np.flatnonzero(mom['mask'])
            np.savez(f'{OUT}/{sample}_bin{t}_rot{rot}.npz', idx=idx, m1=mom['m1'][idx], m2=mom['m2'][idx],
                     lam=lam[idx], N=mom['N'][idx])
            print('rot', rot, 'bin', t, 'pixels', len(idx), 'mean m1', mom['m1'][idx].mean(), time.time() - t0,
                  flush=True)
print('done', time.time() - t0)
