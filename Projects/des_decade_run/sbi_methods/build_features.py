#!/usr/bin/env python3
"""Feature and parameter tables of the LCDM CPU archive for the SBI methodology study (sbi_methods).

Reads the validated CESGA LCDM archive (801 simulations x 16 tasks) and the matching observed-data vector, and writes
OUT/features_<stat>.npz (values: sims x 16 tasks x 4 samples x n_features; labels; data vector) for the requested
statistic families, and OUT/params.npz (per task: global parameters, IA model flag, per-sample nuisances).
Rows are matched across samples by the exact task identifier (sim, IA model, baryon draw, rotation).

Statistic families: mom2, mom3 (from moments), cumulants, peaks (peaks + totals), minkowski, pdf.

usage: build_features.py OUT [--stats mom2 mom3 ...] [--procs 64]
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

A = Path('/global/cfs/cdirs/m5099/des_decade_run_outputs/measurements/lcdm/cpu/extracted')
DATA = Path('/global/cfs/cdirs/m5099/des_decade_run_outputs/measurements/lcdm/cpu/data/data_maps/DES_DECADE_v1/stats_data_b0_r0.npz')
SETS = ['DESY6', 'BFD', 'SGC', 'NGC']
TASKS = [f'{m}_b{b}_r{r}' for m in ('halo', 'nla') for b in (0, 1) for r in range(4)]
GLOBAL = ['Omega_m', 'sigma_8', 'h', 'n_s', 'Omega_b', 'm_nu', 'M_c', 'theta_ej', 'eta',
          'A_IA', 'eta_IA', 'IA_a_c', 'IA_eta_c', 'IA_A_s', 'IA_eta_s', 'IA_f_c', 'IA_A_c']
PER_SAMPLE = ['dm', 'dz', 'bias_sc', 'bias_sc_slope']


def family(name, z, s):
    if name in ('mom2', 'mom3'):
        lab = z[f'{s}/moments/labels'].astype(str)
        sel = np.array([l.startswith(name + '|') for l in lab])
        return z[f'{s}/moments/values'][sel], lab[sel]
    if name == 'peaks':
        return (np.r_[z[f'{s}/peaks/values'], z[f'{s}/peaks/totals']],
                np.r_[z[f'{s}/peaks/labels'].astype(str), z[f'{s}/peaks/totals_labels'].astype(str)])
    return z[f'{s}/{name}/values'], z[f'{s}/{name}/labels'].astype(str)


def one(args):
    sim, stats = args
    F = {st: [] for st in stats}
    G = np.full((16, len(GLOBAL)), np.nan)
    S = np.full((16, 4, len(PER_SAMPLE), 4), np.nan)
    for i, t in enumerate(TASKS):
        z = np.load(A / sim / f'stats_{t}.npz')
        meta = json.loads(str(z['meta/json']))
        assert meta['sim_id'] == sim
        for st in stats:
            F[st].append(np.stack([family(st, z, s)[0] for s in SETS]))
        for k, p in enumerate(GLOBAL):
            key = f'params/DESY6/{p}'
            if key in z.files:
                try:
                    G[i, k] = float(z[key])
                except (TypeError, ValueError):
                    pass
        for j, s in enumerate(SETS):
            for k, p in enumerate(PER_SAMPLE):
                S[i, j, k] = z[f'params/{s}/{p}']
            assert abs(float(z[f'params/{s}/Omega_m']) - G[i, 0]) < 1e-12
    return {st: np.array(v, np.float64) for st, v in F.items()}, G, S


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--stats', nargs='+', default=['mom2', 'mom3'])
    ap.add_argument('--procs', type=int, default=64)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sims = json.load(open(A / 'manifest.json'))['simulations']
    with Pool(a.procs) as p:
        res = p.map(one, [(s, a.stats) for s in sims], chunksize=2)
    z0 = np.load(A / sims[0] / f'stats_{TASKS[0]}.npz')
    d = np.load(DATA)
    for st in a.stats:
        X = np.stack([r[0][st] for r in res])
        labels = np.stack([family(st, z0, s)[1] for s in SETS])
        xd = np.stack([family(st, d, s)[0] for s in SETS]).astype(np.float64)
        dl = np.stack([family(st, d, s)[1] for s in SETS])
        assert np.array_equal(dl, labels), st
        np.savez(out / f'features_{st}.npz', X=X, labels=labels, x_data=xd, sets=SETS, tasks=TASKS, sims=sims)
        print(st, X.shape, flush=True)
    if not (out / 'params.npz').exists():
        G = np.stack([r[1] for r in res]); S = np.stack([r[2] for r in res])
        np.savez(out / 'params.npz', G=G, global_names=GLOBAL, S=S, per_sample_names=PER_SAMPLE,
                 ia_nla=np.array([[t.startswith('nla') for t in TASKS]] * len(sims)), sets=SETS, tasks=TASKS, sims=sims)
        print('params', G.shape, S.shape)


if __name__ == '__main__':
    main()
