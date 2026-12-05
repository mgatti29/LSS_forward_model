#!/usr/bin/env python3
"""Validation of the observed-data maps and measurement (make_data_maps.py, measure_data.py): historical data vectors,
data-internal correlations, masks, labels, hashes.

  hist    driver output with the historical definition (tests/config_historical_data.json) vs the stored 2026-04
          data vectors data_DV_<S>{,_peaks_minima,_minkowski}.npy (DESY6, SGC, NGC; $LFM_DESY3_DIR/../DESY6_mocks).
  sign    absolute sign: kappa_E of the highest bin x density contrast of the lowest bin (lensing by the foreground
          galaxies, > 0 when kappa_E correlates with mass) and kappa_E(mdet) x kappa_E(BFD) per bin (> 0), at 24'/48'.
  labels  data output vs a mock output of the same configuration: identical (set, statistic) entries, labels, order,
          and the data mock_config_hash equal to the mock config_hash.

usage: validate_data.py OUT_JSON --maps DATA_DIR [--hist STATS.npz DV_DIR] [--labels DATA.npz MOCK.npz]
"""
import argparse
import json
from pathlib import Path

import healpy as hp
import numpy as np

from LSS_forward_model import summary_statistics as ss

NSIDE, LMAX, LMIN = 1024, 2000, 50


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return dict(shape=[list(a.shape), list(b.shape)])
    d = np.abs(a - b)
    nz = np.abs(b) > 0
    return dict(n=int(a.size), n_differ=int(np.sum(a != b)), max_abs=float(d.max(initial=0)),
                max_rel=float((d[nz]/np.abs(b[nz])).max(initial=0)), sum_abs_diff_over_sum=float(d.sum()/max(np.abs(b).sum(), 1e-300)))


def hist(stats, dv_dir):
    out = {}
    with np.load(stats) as z:
        for s in ('DESY6', 'SGC', 'NGC'):
            if f'{s}/moments/values' not in z.files:
                continue
            m = np.load(Path(dv_dir)/f'data_DV_{s}.npy', allow_pickle=True).item()
            pk = np.load(Path(dv_dir)/f'data_DV_{s}_peaks_minima.npy', allow_pickle=True).item()
            r = dict(moments=rel(z[f'{s}/moments/values'], np.concatenate([m['mom_2'], m['mom_3']])),
                     peaks_minima=rel(z[f'{s}/peaks/values'], np.asarray(pk['peaks_minima'], float)))
            mf = Path(dv_dir)/f'data_DV_{s}_minkowski.npy'
            if mf.exists():
                r['minkowski'] = rel(z[f'{s}/minkowski/values'], np.load(mf, allow_pickle=True).item()['minkowski'])
            out[s] = r
    return out


def kappa(d, scales):
    npix = hp.nside2npix(NSIDE)
    e1, e2 = (ss.sparse_to_map(d['idx_'], d[k], npix) for k in ('e1', 'e2'))
    _, alm = ss.ks_E_map(e1, e2, NSIDE, LMAX, LMIN)
    mask = np.zeros(npix, bool)
    mask[d['idx_']] = True
    return list(ss.smoothed_maps(alm, NSIDE, LMAX, scales)), mask


def corr(a, b, m):
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float(np.sum(a*b)/np.sqrt(np.sum(a*a)*np.sum(b*b)))


def sign(maps_dir, scales=(24, 48)):
    out = {}
    D = {s: np.load(Path(maps_dir)/f'data_{s}.npy', allow_pickle=True).item() for s in ('DESY6', 'BFD', 'SGC', 'NGC')
         if (Path(maps_dir)/f'data_{s}.npy').exists()}
    npix = hp.nside2npix(NSIDE)
    for s, d in D.items():                    # lensing of the highest bin by the lowest-bin galaxies
        bins = sorted(k for k in d if isinstance(k, (int, np.integer)))
        n = ss.sparse_to_map(d[bins[0]]['idx_'], d[bins[0]]['n_source'], npix)
        m0 = n > 0
        dg = np.where(m0, n/n[m0].mean() - 1, 0.0)
        alm = hp.map2alm(dg, lmax=LMAX)
        alm = hp.almxfl(alm, (np.arange(LMAX + 1) >= LMIN).astype(float))
        k, mk = kappa(d[bins[-1]], scales)
        out[f'{s}_kappaE{bins[-1]}_x_delta{bins[0]}'] = {
            sc: corr(k[j], hp.alm2map(hp.almxfl(alm, ss.window(LMAX, sc, 'tophat')), NSIDE, lmax=LMAX), m0 & mk)
            for j, sc in enumerate(scales)}
    if 'DESY6' in D and 'BFD' in D:
        for b in range(4):
            km, mm_ = kappa(D['DESY6'][b], scales)
            kb, mb = kappa(D['BFD'][b], scales)
            out[f'mdet_x_BFD_bin{b}'] = {sc: corr(km[j], kb[j], mm_ & mb) for j, sc in enumerate(scales)}
            # same with the BFD e2 sign flipped (a wrong relative convention mixes E and B: correlation ~ 0)
            flip = dict(D['BFD'][b], e2=-D['BFD'][b]['e2'])
            kf, _ = kappa(flip, scales[:1])
            out[f'mdet_x_BFD_bin{b}_e2flipped'] = {scales[0]: corr(km[0], kf[0], mm_ & mb)}
    return out


def labels(data, mock):
    out = {}
    with np.load(data) as a, np.load(mock) as b:
        for k in sorted(x for x in a.files if x.endswith('/labels') and 'totals' not in x):
            s = k.rsplit('/', 1)[0]
            out[s] = dict(labels_equal=bool(k in b.files and np.array_equal(a[k], b[k])),
                          n=int(a[k].size),
                          mock_hash_equal=bool(f'{s}/config_hash' in b.files and
                                               str(a[f'{s}/mock_config_hash']) == str(b[f'{s}/config_hash'])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out_json')
    ap.add_argument('--maps')
    ap.add_argument('--hist', nargs=2)
    ap.add_argument('--labels', nargs=2)
    args = ap.parse_args()
    res = {}
    if args.hist:
        res['historical'] = hist(*args.hist)
    if args.maps:
        res['sign'] = sign(args.maps)
    if args.labels:
        res['labels'] = labels(*args.labels)
    Path(args.out_json).write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
