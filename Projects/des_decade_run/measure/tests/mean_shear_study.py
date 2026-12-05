#!/usr/bin/env python3
"""Mean shear per tomographic bin: data, mocks, and the effect of removing it on the summary statistics.

  data DATA_DIR                 per sample and bin: catalogue-level weighted mean (pixel weights sum w; BFD N, the
                                count estimator's catalogue mean -(Rbar^-1 sum Q)/sum N), uniform pixel mean, shape-noise
                                error of the weighted mean sqrt(sum W^2 var_e)/sum W; catalogue convention (e1, e2).
                                Template: kappa_E (KS, 50 <= l <= 2000, top hat) of a unit constant shear on each mask,
                                rms per scale, and the data kappa rms per scale.
  raw_desy6                     DES Y6 mdet before the catalogue mean subtraction (gauss_g / <R>, per bin, weights w).
  mocks_hist DATA_DIR N         historical RR2-era mocks (runsT, first N sims, rot 0-3, noise 0; DESY6, SGC, NGC):
                                weighted means of the total, signal (g_map) and noise-only (e_n) maps.
  mocks_new DATA_DIR SIM        the des_decade_v0.3 mocks of SIM (16 maps per sample, all four samples).
  impact OUT_NO OUT_MS ...      statistics with and without per-bin mean subtraction: data (stats_data_b0_r0.npz) and
                                mocks (stats_*.npz of one simulation), difference in units of the mock scatter.

usage: mean_shear_study.py OUT_JSON PART [args]     (writes/updates OUT_JSON[PART])
"""
import glob
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import healpy as hp
import numpy as np

from LSS_forward_model import summary_statistics as ss

NSIDE, LMAX, LMIN, SCALES = 1024, 2000, 50, [3, 6, 12, 24, 48, 96, 192]
NPIX = hp.nside2npix(NSIDE)
SIGN = np.array([-1.0, 1.0])            # make_data_maps.DATA_SIGN (map = SIGN * catalogue)
HIST = '/global/cfs/cdirs/m5099/DESY6_mocks'


def wmean(w, e1, e2):
    return [float(np.sum(w*e1)/np.sum(w)), float(np.sum(w*e2)/np.sum(w))]


def data(data_dir):
    out = {}
    for s in ('DESY6', 'BFD', 'SGC', 'NGC'):
        f = Path(data_dir)/f'data_{s}.npy'
        if not f.exists():
            continue
        D = np.load(f, allow_pickle=True).item()
        out[s] = {}
        for b in sorted(k for k in D if isinstance(k, (int, np.integer))):
            d = D[b]
            W = d['n_source'] if s == 'BFD' else d['w_sum']
            r = dict(weighted=list(SIGN*wmean(W, d['e1'], d['e2'])), uniform=list(SIGN*wmean(np.ones_like(W), d['e1'], d['e2'])),
                     noise_sigma=float(np.sqrt(np.sum(W**2*d['var_e']))/np.sum(W)), npix=int(d['idx_'].size))
            mask = np.zeros(NPIX, bool)
            mask[d['idx_']] = True
            tmpl, kap = {}, {}
            for c, (a1, a2) in (('e1', (1.0, 0.0)), ('e2', (0.0, 1.0))):
                g1, g2 = np.where(mask, a1, 0.0), np.where(mask, a2, 0.0)
                _, alm = ss.ks_E_map(g1, g2, NSIDE, LMAX, LMIN)
                tmpl[c] = {sc: float(np.sqrt(np.mean(m[mask]**2))) for sc, m in zip(SCALES, ss.smoothed_maps(alm, NSIDE, LMAX, SCALES))}
            _, alm = ss.ks_E_map(ss.sparse_to_map(d['idx_'], d['e1'], NPIX), ss.sparse_to_map(d['idx_'], d['e2'], NPIX), NSIDE, LMAX, LMIN)
            kap = {sc: float(np.std(m[mask])) for sc, m in zip(SCALES, ss.smoothed_maps(alm, NSIDE, LMAX, SCALES))}
            mu = np.array(r['weighted'])            # kappa_E of the removed constant (map convention), rms per scale
            g1, g2 = np.where(mask, SIGN[0]*mu[0], 0.0), np.where(mask, SIGN[1]*mu[1], 0.0)
            _, alm = ss.ks_E_map(g1, g2, NSIDE, LMAX, LMIN)
            dk = {sc: float(np.sqrt(np.mean(m[mask]**2))) for sc, m in zip(SCALES, ss.smoothed_maps(alm, NSIDE, LMAX, SCALES))}
            r.update(template_rms_per_unit_shear=tmpl, kappa_rms_data=kap, delta_kappa_rms=dk,
                     delta_over_kappa_rms={sc: dk[sc]/kap[sc] for sc in SCALES})
            out[s][int(b)] = r
            print(s, b, r['weighted'], r['noise_sigma'], {sc: round(r['delta_over_kappa_rms'][sc], 4) for sc in SCALES}, flush=True)
    return out


def raw_desy6(path='/global/cfs/cdirs/des/y6kp-cats/final_version/metadetect_2024-11-07.hdf5'):
    import h5py
    out = {}
    with h5py.File(path, 'r') as f:
        for i in range(4):
            def col(t, c):
                return np.array(f[t][f'tomo_bin_{i}'][c])
            w, g1, g2 = col('noshear', 'w'), col('noshear', 'gauss_g_1'), col('noshear', 'gauss_g_2')
            m = {t: np.sum(col(t, 'w')*col(t, 'gauss_g_' + t[0]))/np.sum(col(t, 'w')) for t in ('1p', '1m', '2p', '2m')}
            R11, R22 = (m['1p'] - m['1m'])/0.02, (m['2p'] - m['2m'])/0.02
            R = 0.5*(R11 + R22)
            out[i] = dict(R11=float(R11), R22=float(R22), mean_g_over_R=[float(np.sum(w*g1)/np.sum(w)/R), float(np.sum(w*g2)/np.sum(w)/R)],
                          n=int(w.size), noise_sigma=float(np.sqrt(0.5*np.sum(w**2*(g1**2 + g2**2)))/np.sum(w)/R))
            print('raw DESY6', i, out[i], flush=True)
    return out


def _weights(data_dir, s):
    with np.load(Path(data_dir)/f'pixel_weights_{s}.npz') as z:
        W = {}
        for b in range(4):
            w = np.zeros(NPIX)
            w[z[f'idx_{b}']] = z[f'w_{b}']
            W[b] = w
    return W


WCACHE = {}


def _hist_one(args):
    data_dir, s, fn = args
    import h5py
    r = int(Path(fn).name.split('_')[3])
    if s not in WCACHE:
        WCACHE[s] = _weights(data_dir, s)
    src = ss.frame_pixels(NSIDE, r) if r else None
    out = []
    with h5py.File(fn, 'r') as f:
        for b in range(4):
            W = WCACHE[s][b]
            if src is not None:
                Ws = np.zeros(NPIX)
                Ws[src] = W
                W = Ws
            idx = f[str(b)]['idx_'][()]
            w = W[idx]
            row, bad = [], 0.0
            for k1, k2 in (('e1', 'e2'), ('g1_map', 'g2_map'), ('e1n', 'e2n')):
                a1, a2 = f[str(b)][k1][()], f[str(b)][k2][()]
                if a1.size != idx.size:                      # full-sky arrays
                    a1, a2 = a1[idx], a2[idx]
                ok = np.isfinite(a1) & np.isfinite(a2)
                row += wmean(w[ok], a1[ok], a2[ok])
                bad = max(bad, float(np.mean(~ok)))
            row.append(float(np.sum(w == 0)/w.size))
            row.append(bad)
            out.append(row)
    return s, fn, out


def mocks_hist(data_dir, n):
    sims = sorted(glob.glob(f'{HIST}/runsT/run*'))[:int(n)]
    jobs = [(data_dir, s, f'{d}/maps_Gower_baryonified_{r}_0_0_{s}.h5') for s in ('DESY6', 'SGC', 'NGC') for d in sims for r in range(4)]
    jobs = [j for j in jobs if Path(j[2]).exists()]
    with Pool(32) as p:
        res = p.map(_hist_one, jobs, chunksize=1)
    out = {}
    for s in ('DESY6', 'SGC', 'NGC'):
        a = np.array([r for ss_, fn, r in res if ss_ == s])        # (files, bin, 7)
        if not a.size:
            continue
        out[s] = dict(n_maps=int(a.shape[0]), zero_weight_fraction_max=float(a[..., 6].max()),
                      nonfinite_fraction_max=float(a[..., 7].max()))
        for b in range(4):
            out[s][b] = {k: dict(mean=[float(x) for x in a[:, b, i:i + 2].mean(0)], std=[float(x) for x in a[:, b, i:i + 2].std(0)])
                         for k, i in (('total', 0), ('signal', 2), ('noise', 4))}
        print(s, json.dumps(out[s]), flush=True)
    return out


def mocks_new(data_dir, sim):
    out = {}
    for s in ('DESY6', 'BFD', 'SGC', 'NGC'):
        W0 = None if s == 'BFD' else _weights(data_dir, s)
        vals = []
        for fn in sorted(glob.glob(f'{sim}/mock_*_b*_r*_{s}.npy')):
            r = int(Path(fn).name.split('_')[3][1:])
            D = np.load(fn, allow_pickle=True).item()
            src = ss.frame_pixels(NSIDE, r) if (r and s != 'BFD') else None
            row = []
            for b in range(4):
                d = D[b]
                if s == 'BFD':
                    w = d['n_source'].astype(float)
                else:
                    W = W0[b]
                    if src is not None:
                        Ws = np.zeros(NPIX)
                        Ws[src] = W
                        W = Ws
                    w = W[d['idx_']]
                row.append(wmean(w, d['e1'].astype(float), d['e2'].astype(float)))
            vals.append(row)
        a = np.array(vals)
        out[s] = {'n_maps': int(a.shape[0])}
        out[s].update({b: dict(mean=[float(x) for x in a[:, b].mean(0)], std=[float(x) for x in a[:, b].std(0)],
                               max_abs=float(np.abs(a[:, b]).max())) for b in range(4)})
        print(s, json.dumps(out[s]), flush=True)
    return out


def _scale_of(label):
    return label.split('|')[2] if label.count('|') >= 2 else label.split('|')[-1]


def impact(data_no, data_ms, mock_no_dir, mock_ms_dir):
    """Delta = stat(mean subtracted) - stat(not); per (set, stat, scale): max and rms of |Delta|/sigma_mock with
    sigma_mock the scatter of the mocks without subtraction (one simulation, 16 maps: rotations dominate)."""
    out = {}
    mfiles = sorted(Path(mock_no_dir).rglob('stats_*.npz'))
    with np.load(data_no) as a, np.load(data_ms) as b:
        for k in sorted(x for x in a.files if x.endswith('/values')):
            set_, stat = k.split('/')[:2]
            lab = a[k.replace('values', 'labels')]
            mock_no = np.array([np.load(f)[k] for f in mfiles])
            mock_ms = np.array([np.load(Path(mock_ms_dir)/f.relative_to(mock_no_dir))[k] for f in mfiles])
            sig = mock_no.std(0)
            sig = np.where(sig > 0, sig, np.nan)
            dd = (b[k] - a[k])/sig
            dm = (mock_ms - mock_no)/sig
            r = {}
            for sc in SCALES:
                sel = np.array([_scale_of(l) == str(sc) for l in lab])
                if not sel.any():
                    continue
                r[sc] = dict(data_max=float(np.nanmax(np.abs(dd[sel]))), data_rms=float(np.sqrt(np.nanmean(dd[sel]**2))),
                             mock_max=float(np.nanmax(np.abs(dm[:, sel]))), mock_rms=float(np.sqrt(np.nanmean(dm[:, sel]**2))))
            out[f'{set_}/{stat}'] = r
            print(set_, stat, {sc: (round(v['data_max'], 3), round(v['mock_max'], 3)) for sc, v in r.items()}, flush=True)
    return out


def main():
    out_json, part, args = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    res = {'data': data, 'raw_desy6': raw_desy6, 'mocks_hist': mocks_hist, 'mocks_new': mocks_new, 'impact': impact}[part](*args)
    old = json.loads(out_json.read_text()) if out_json.exists() else {}
    old[part] = res
    out_json.write_text(json.dumps(old, indent=1) + '\n')


if __name__ == '__main__':
    main()
