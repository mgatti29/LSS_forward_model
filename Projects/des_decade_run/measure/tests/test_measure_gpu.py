#!/usr/bin/env python3
"""Regression test of measure_gpu.py (needs one GPU, ~5 min; --prep-only: step 0 alone, CPU).

0. the driver's harmonic-space mass-map alm (ks_E_alm + data_frame_alm) against the production map route
   (ks_E_map + to_data_frame of measure_mocks.Fields.prepare) for rotations 0 and --rot: masks identical, alm
   identical at r = 0 and within 1e-6 of the largest coefficient for rotated mocks (iter-3 re-analysis residual);
1. runs the driver on one mock task and one set (--raw), then again: the second run must skip (restartability);
2. recomputes the same coefficients directly (production mass map functions -> DirectionalCrossST -> reduce) and
   compares every family (values identical up to float roundoff, labels identical);
3. checks the stored hashes, parameters, meta and the coefficient counts (8582 for 4 bins, iso_parity).
The estimator itself is tested by validate_dst.py and independent_check.py (this directory).

usage: python test_measure_gpu.py SIM_DIR OUT_DIR [--set DESY6] [--wavelet complex] [--rot 1] [--prep-only]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MEASURE = HERE.parent


def production_alms(mm, ss, mock, cfg, names):
    """alm and masks of the production map route (measure_mocks.Fields.prepare, step by step)."""
    m = cfg['maps']
    npix = 12 * m['nside'] ** 2
    F = mm.Fields(mock, cfg, '.', {})
    alms, masks = [], []
    for name in names:
        obs, b = mm.parse_field(name)
        x = obs[0]
        o = cfg['observables'][x]
        d = mock.data(x)[b]
        v1, v2 = d['e1'], d['e2']
        if m.get('mean_subtraction'):
            w = F.mean_weights(x, b, d, o['frame'])
            v1 = v1 - np.sum(w*v1, dtype=np.float64)/np.sum(w)
            v2 = v2 - np.sum(w*v2, dtype=np.float64)/np.sum(w)
        e1, e2 = ss.sparse_to_map(d['idx_'], v1, npix), ss.sparse_to_map(d['idx_'], v2, npix)
        mask = np.zeros(npix, bool)
        mask[d['idx_']] = True
        src = F.frame(m['nside']) if o['frame'] == 'simulation' else None
        mask = mask[src] if src is not None else mask
        E, alm = ss.ks_E_map(e1, e2, m['nside'], m['lmax'], m['lmin'], iter=m.get('ks_iter', 0))
        alms.append(ss.to_data_frame(E, alm, src, m['lmax'])[1])
        masks.append(mask)
    return np.array(alms), masks


def check_prep(a, cfg):
    sys.path.insert(0, str(MEASURE))
    import measure_mocks as mm
    import measure_gpu as mg
    from LSS_forward_model import summary_statistics as ss
    ok = True
    names = cfg['sets'][a.set]['fields']
    npix = 12 * cfg['maps']['nside'] ** 2
    for r in sorted({0, a.rot}):
        mock = mm.Mock(a.sim, a.model, 0, r, cfg)
        fast, fmasks, _ = mg.mass_map_alms(mock, cfg, names, {})
        prod, pmasks = production_alms(mm, ss, mock, cfg, names)
        same_mask = all(np.array_equal(np.unpackbits(f, count=npix).astype(bool), p) for f, p in zip(fmasks, pmasks))
        e = max(np.abs(f - p).max() / np.abs(p).max() for f, p in zip(fast, prod))
        tol = 0.0 if r == 0 else 1e-6
        print(f'prep r{r}: harmonic vs production map route max rel {e:.1e} (tolerance {tol:g}), masks {same_mask}')
        ok &= same_mask and e <= tol
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sim')
    ap.add_argument('out')
    ap.add_argument('--set', default='DESY6')
    ap.add_argument('--wavelet', default='complex')
    ap.add_argument('--model', default='halo')
    ap.add_argument('--rot', type=int, default=1)
    ap.add_argument('--prep-only', action='store_true')
    a = ap.parse_args()
    cfg = json.loads((MEASURE/'config/measure.json').read_text())
    ok = check_prep(a, cfg)
    if a.prep_only:
        print('PASS' if ok else 'FAIL')
        sys.exit(0 if ok else 1)
    cmd = [sys.executable, str(MEASURE/'measure_gpu.py'), a.sim, '--models', a.model, '--baryons', '0', '--rots',
           str(a.rot), '--sets', a.set, '--wavelet', a.wavelet, '--out', a.out, '--raw', '--prefetch', '1']
    r1 = subprocess.run(cmd, capture_output=True, text=True)
    print(r1.stdout[-2000:], r1.stderr[-2000:])
    ok &= r1.returncode == 0
    r2 = subprocess.run(cmd, capture_output=True, text=True)
    ok &= r2.returncode == 0 and 'complete' in r2.stdout
    print('restart skips a complete task:', 'complete' in r2.stdout)

    sys.path.insert(0, str(MEASURE))
    import measure_mocks as mm
    import measure_gpu as mg
    from LSS_forward_model import summary_statistics_gpu as D
    import jax
    jax.config.update('jax_enable_x64', True)
    mock = mm.Mock(a.sim, a.model, 0, a.rot, cfg)
    z = mm.read_existing(mm.output_path(mock, a.out, 'stats_gpu'))
    s = mg.dst_settings(cfg)
    s['wavelet'] = a.wavelet
    names = cfg['sets'][a.set]['fields']
    alms, masks, _ = mg.mass_map_alms(mock, cfg, names, {})
    npix = 12 * cfg['maps']['nside'] ** 2
    mask = np.logical_and.reduce([np.unpackbits(m, count=npix).astype(bool) for m in masks])
    est = D.DirectionalCrossST(mask, lmax=s['lmax'], J_min=s['J_min'], wavelet=s['wavelet'], cut=s['cut'],
                               refine=s['refine'], pad=s.get('pad', 0.0))
    raw = est.raw(np.array([mg.pad_alm(x, cfg['maps']['lmax'], s['lmax']) for x in alms]))
    red = D.reduce(raw, level=s['level'])
    n = 0
    for f in D.FAMILIES:
        k = f'{a.set}/dst_{a.wavelet}_{f}'
        v = z[f'{k}/values']
        e = np.max(np.abs(v - red[f])) / np.max(np.abs(red[f]))
        same_lab = np.array_equal(z[f'{k}/labels'], red[f + '_labels'])
        h = str(z[f'{k}/config_hash']) == mg.family_hash(cfg, a.set, names, f, s)
        er = np.max(np.abs(z[f'{a.set}/dst_{a.wavelet}_raw/{f}'] - raw[f])) / np.max(np.abs(raw[f]))
        print(f'{f}: {v.size} coefficients, driver vs direct max rel {e:.1e} (raw {er:.1e}), labels {same_lab}, hash {h}')
        ok &= e < 1e-10 and er < 1e-10 and same_lab and h
        n += v.size
    print('total coefficients', n)
    ok &= n == 8582
    meta = json.loads(str(z['meta/json']))
    ok &= meta['sim_id'] == mock.sim_id and meta['rotation'] == a.rot
    print('params entries:', len([k for k in z if k.startswith('params/')]), 'mean shears:',
          len([k for k in z if k.startswith('mean_shear/')]))
    ok &= any(k.startswith('params/') for k in z)
    print('PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
