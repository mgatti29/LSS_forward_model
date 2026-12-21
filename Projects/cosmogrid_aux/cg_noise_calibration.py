#!/usr/bin/env python3
"""Calibration of the rotation-scatter noise unit against the scatter across independent N-body runs.

Ensemble: cosmo_172798 gravity-only, runs 0-6 (run 0 = pilot run_0_dmo, runs 1-6 = noise_calib, --dmo-only), each with
4 rotations; every run has its own initial conditions and its own noise/nuisance seeds (stable_seed(sim_id, ...)).
  sigma_rot : within-run scatter over the 4 rotations, pooled over runs (7 x 3 dof) - the unit used in the pilot
              baryon response (there pooled over 5 cosmologies)
  sigma_run : scatter over the 7 runs at fixed rotation index, pooled over the 4 rotation indices (4 x 6 dof) = the
              per-realisation noise of one mock (cosmic variance + shape/SC noise + nuisance)
  sigma_avg : scatter over runs of the 4-rotation average (6 dof) = noise of a rotation-averaged data vector
Ratios per entry, summarised per sample/statistic (median, 16-84%).  CPU statistics (frozen v1) always; GPU dST if
stats_gpu exists for all runs.
Output: reports/noise_calibration/noise_calibration.json (+ sigma npz on /pscratch).
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = Path('/pscratch/sd/m/mgatti/cosmogrid_aux/v0_pilot')
SETS = ['DESY6', 'NGC', 'SGC', 'BFD']
STATS = ['moments', 'peaks', 'minkowski', 'pdf', 'cumulants', 'minkowski_corrected']
DST = ['P00', 'S1', 'D01', 'D11', 'C01', 'C11']
RUNS = [P/'stats_cpu/cosmo_172798/run_0_dmo'] + [P/f'noise_calib/stats_cpu/cosmo_172798/run_{i}' for i in range(1, 7)]
GRUNS = [P/'noise_calib/stats_gpu/cosmo_172798/run_0_dmo'] + \
        [P/f'noise_calib/stats_gpu/cosmo_172798/run_{i}' for i in range(1, 7)]


def val(z, k):
    v = z[k]
    return (np.abs(v) if v.dtype.kind == 'c' else v).ravel().astype(float)


def load(runs, pat, keys):
    return {k: np.array([[val(np.load(r/pat.format(rot), allow_pickle=True), k) for rot in range(4)] for r in runs])
            for k in keys}                                                       # (runs, rots, n)


def sigmas(x):
    nr, nrot, _ = x.shape
    s_rot = np.sqrt(((x - x.mean(1, keepdims=True))**2).sum((0, 1))/(nr*(nrot - 1)))
    s_run = np.sqrt(((x - x.mean(0, keepdims=True))**2).sum((0, 1))/(nrot*(nr - 1)))
    s_avg = x.mean(1).std(0, ddof=1)
    return s_rot, s_run, s_avg


def summ(a, good):
    a = a[good]
    return dict(median=float(np.median(a)), p16=float(np.percentile(a, 16)), p84=float(np.percentile(a, 84)),
                n=int(good.sum()))


def main():
    res = dict(ensemble='cosmo_172798 gravity-only runs 0-6 x rotations 0-3', definitions=__doc__.split('\n\n')[0])
    keys = [f'{s}/{t}/values' for s in SETS for t in STATS]
    X = load(RUNS, 'stats_noia_b0_r{}.npz', keys)
    out = {}
    blocks = [('cpu', X)]
    if all((g/'stats_gpu_noia_b0_r3.npz').exists() for g in GRUNS):
        blocks.append(('gpu_dst', load(GRUNS, 'stats_gpu_noia_b0_r{}.npz',
                                       [f'{s}/dst_complex_{f}/values' for s in SETS for f in DST])))
    for name, D in blocks:
        for k, x in D.items():
            s_rot, s_run, s_avg = sigmas(x)
            good = (s_rot > 0) & (s_run > 0)
            out[k] = dict(s_rot=s_rot, s_run=s_run, s_avg=s_avg)
            fam = k.rsplit('/', 1)[0]
            res.setdefault(name, {})[fam] = dict(run_over_rot=summ(s_run/np.where(good, s_rot, 1), good),
                                                 avg4_over_rot=summ(s_avg/np.where(good, s_rot, 1), good),
                                                 avg4_over_run=summ(s_avg/np.where(good, s_run, 1), good))
    # per statistic family pooled over samples
    for name in [b[0] for b in blocks]:
        fams = sorted({f.split('/', 1)[1] for f in res[name]})
        res[name + '_by_family'] = {f: float(np.median([res[name][f'{s}/{f}']['run_over_rot']['median'] for s in SETS]))
                                    for f in fams}
    np.savez(P/'noise_calib'/'sigmas.npz', **{f'{k}|{q}': v for k, d in out.items() for q, v in d.items()})
    o = HERE/'reports'/'noise_calibration'
    o.mkdir(parents=True, exist_ok=True)
    (o/'noise_calibration.json').write_text(json.dumps(res, indent=1) + '\n')
    for name in [b[0] for b in blocks]:
        print(name)
        for f, v in res[name].items():
            r, a = v['run_over_rot'], v['avg4_over_run']
            print(f'  {f:32s} run/rot {r["median"]:.2f} [{r["p16"]:.2f},{r["p84"]:.2f}]  avg4/run {a["median"]:.2f}')


if __name__ == '__main__':
    main()
