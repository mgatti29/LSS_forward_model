#!/usr/bin/env python3
"""Measured (sn_measure.py, Poisson realisations through the signal chain) vs analytic Poisson noise of
nbval_compare.shot_noise for Gower St Fiducial run 1 (big, small), per sample, tomographic bin and bandpower.

Writes <workdir>/shot_noise_validation/{noise_cal.json, sn_validation.npz} and a diagnostic figure.  noise_cal.json
'ratio_21' (4 x 21) = measured/analytic, used optionally by nbval_figures.fig_final (applied to all runs of a suite:
the Poisson realisation depends only on the mean count per shell, which is identical across runs of a suite).
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nbval_config as C            # noqa: E402
import nbval_compare as NC          # noqa: E402

ROWS = dict(large='fid_1_big', small='fidsmall_1')


def main(tag='_v2'):
    cfg = C.load(None)
    W = Path(C.need(cfg, 'workdir'))
    res = W/('results' + tag)
    d = np.load(res/'bandpowers.npz')
    idx = json.loads((res/'index.json').read_text())
    od = W/'shot_noise_validation'
    od.mkdir(exist_ok=True)
    out, arrays = {}, {}
    for suite, name in ROWS.items():
        z = np.load(W/'out_sn'/f'sn_fid_{name.split("_", 1)[1] if suite == "large" else "1_small"}.npz',
                    allow_pickle=True)
        for s in ('DESY6', 'NGC'):
            row = [r for r in idx['rows'] if r['name'] == name and r['sample'] == s][0]
            pairs = [tuple(p) for p in row['pairs']]
            cl = z[f'{s}__cl_cb']                                # (4, 4, LMAX+1), measured noise
            meas = NC.binned(np.array([cl[b, b] for b in range(4)]))
            ana = np.array([d[f'{name}|{s}|noise'][pairs.index((b, b))] for b in range(4)])
            sig = np.array([d[f'{name}|{s}|meas'][pairs.index((b, b))] for b in range(4)])
            # Gaussian error of a white-noise power estimate per band: sqrt(2/N_modes)
            from nbval_conventions import EDGES
            nmodes = np.array([np.sum(2*np.arange(lo, hi) + 1) for lo, hi in zip(EDGES[:-1], EDGES[1:])])
            r = meas/ana
            out[f'{s}|{suite}'] = dict(ratio_21=r.tolist(), err_21=np.sqrt(2/nmodes).tolist(),
                                       share_analytic_pct=(100*ana/sig).tolist(),
                                       share_measured_pct=(100*meas/sig).tolist(),
                                       ratio_mean_l_gt_300=[float(np.average(r[b][d['ell'] > 300],
                                                                             weights=nmodes[d['ell'] > 300]))
                                                            for b in range(4)])
            arrays[f'{s}|{suite}|meas'], arrays[f'{s}|{suite}|ana'] = meas, ana
            arrays[f'{s}|{suite}|signal'] = sig
            print(s, suite, 'measured/analytic, l>300 mean per bin:',
                  np.round(out[f'{s}|{suite}']['ratio_mean_l_gt_300'], 4),
                  ' min/max all bands:', np.round(r.min(), 4), np.round(r.max(), 4))
    arrays['ell'] = d['ell']
    (od/'noise_cal.json').write_text(json.dumps(out, indent=1))
    np.savez(od/'sn_validation.npz', **arrays)
    print('saved', od)


if __name__ == '__main__':
    main(*sys.argv[1:])
