#!/usr/bin/env python3
"""Emulator-domain selection of Gower Street large boxes for the emulator-accuracy figure (Fig. A2).

Reads the run parameters (config params_csv: gowerstreet_params.csv of the label catalogue) and classifies every
run against the calibrated parameter boxes of the theory backends (nbval_conventions.EE2_BOX; GokuNEmu-W box read
from the installed package).  Only runs inside a backend's box are compared with that backend: nbval_theory raises
DomainError otherwise (no silent fallback, no extrapolation in parameter space).

  python nbval_select.py summary                      # inside fractions per model / prescription / backend
  python nbval_select.py select --models wCDM w0waCDM --backend goku-W --n 40 --out sel.json
         [--region data]                              # restrict to 0.72 < S8 < 0.86, 0.22 < Omega_m < 0.40
         [--prescriptions TF CLASS] [--seed 0]
The selection is deterministic (stratified in (Omega_m, S8, w0, wa) with a fixed seed): give the same arguments at
every site.  `select` writes the run list with the backends whose box contains each run; make_tasks.py turns it into
measurement tasks using the config sim_template.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nbval_config as C                      # noqa: E402
from nbval_conventions import EE2_BOX         # noqa: E402

DATA_REGION = dict(S8=(0.72, 0.86), Omega_m=(0.22, 0.40))
GOKU_NAMES = ['Om', 'Ob', 'h', 'As', 'ns', 'w0', 'wa', 'mnu', 'Neff', 'alphas']


def read_runs(cfg):
    rows = list(csv.DictReader(open(C.need(cfg, 'params_csv'))))
    out = []
    for r in rows:
        f = {k: float(r[k]) for k in ('Omega_m', 'Omega_b', 'h', 'A_s', 'n_s', 'w0', 'wa', 'sum_mnu', 'S8', 'sigma8',
                                      'dBoxSize', 'nGrid')}
        out.append(dict(r, **f))
    return out


def in_box(r, backend):
    """(inside, list of parameters outside) for EE2 or GokuNEmu-W (same parameter mapping as nbval_theory)."""
    if backend == 'ee2':
        v = dict(Omega_b=r['Omega_b'], Omega_m=r['Omega_m'], m_nu=r['sum_mnu'], n_s=r['n_s'], h=r['h'], w0=r['w0'],
                 wa=r['wa'], As=r['A_s'])
        bad = [k for k, x in v.items() if not (EE2_BOX[k][0] <= x <= EE2_BOX[k][1])]
    elif backend == 'goku-W':
        from nbval_theory import goku_limits
        from nbval_conventions import GOKU_NEFF
        lim = goku_limits('W')
        x = [r['Omega_m'], r['Omega_b'], r['h'], r['A_s'], r['n_s'], r['w0'], r['wa'], r['sum_mnu'], GOKU_NEFF, 0.0]
        bad = [n for n, xv, (lo, hi) in zip(GOKU_NAMES, x, lim) if not (lo <= xv <= hi)]
    else:
        raise ValueError(backend)
    return not bad, bad


def in_region(r):
    return all(lo < r[k] < hi for k, (lo, hi) in DATA_REGION.items())


def summary(runs):
    import collections
    for be in ('ee2', 'goku-W'):
        for model in ('LCDM', 'wCDM', 'w0waCDM'):
            for pres in ('TF', 'CLASS'):
                sel = [r for r in runs if r['cosmo_model'] == model and r['neutrino_prescription'] == pres]
                if not sel:
                    continue
                ins = [in_box(r, be)[0] for r in sel]
                reg = [r for r in sel if in_region(r)]
                insr = [in_box(r, be)[0] for r in reg]
                out = collections.Counter(p for r in sel for p in in_box(r, be)[1])
                print(f'{be:7s} {model:8s} {pres:5s} N={len(sel):5d} inside={np.mean(ins):.3f} '
                      f'| data region N={len(reg):4d} inside={np.mean(insr) if reg else 0:.3f} '
                      f'| outside by {dict(out.most_common(4))}')


def select(runs, models, backend, n, region, prescriptions, seed, large_only=True):
    pool = [r for r in runs if r['cosmo_model'] in models and r['neutrino_prescription'] in prescriptions
            and in_box(r, backend)[0] and (not region or in_region(r))
            and (not large_only or (r['dBoxSize'] == 1250.0 and r['nGrid'] == 1350))]
    pool.sort(key=lambda r: (r['suite'], r['run']))
    if n and len(pool) > n:
        # stratified: k-means++-like farthest-point sampling in standardised (Omega_m, S8, w0, wa), seeded
        X = np.array([[r['Omega_m'], r['S8'], r['w0'], r['wa']] for r in pool])
        sd = X.std(0); sd[sd == 0] = 1
        X = (X - X.mean(0))/sd
        rng = np.random.default_rng(seed)
        idx = [int(rng.integers(len(pool)))]
        dmin = np.linalg.norm(X - X[idx[0]], axis=1)
        while len(idx) < n:
            j = int(np.argmax(dmin)); idx.append(j)
            dmin = np.minimum(dmin, np.linalg.norm(X - X[j], axis=1))
        pool = [pool[i] for i in sorted(idx)]
    out = []
    for r in pool:
        out.append(dict(suite=r['suite'], run=r['run'], cosmo_model=r['cosmo_model'],
                        neutrino_prescription=r['neutrino_prescription'],
                        params={k: r[k] for k in ('Omega_m', 'S8', 'sigma8', 'Omega_b', 'h', 'A_s', 'n_s', 'w0', 'wa',
                                                  'sum_mnu')},
                        backends=[b for b in ('ee2', 'goku-W') if in_box(r, b)[0]]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['summary', 'select'])
    ap.add_argument('--config', default=None)
    ap.add_argument('--models', nargs='+', default=['wCDM', 'w0waCDM'])
    ap.add_argument('--prescriptions', nargs='+', default=['TF', 'CLASS'])
    ap.add_argument('--backend', default='goku-W', choices=['ee2', 'goku-W'])
    ap.add_argument('--n', type=int, default=0, help='number of runs (0: all inside the box)')
    ap.add_argument('--region', choices=['all', 'data'], default='data')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    cfg = C.load(a.config)
    runs = read_runs(cfg)
    if a.cmd == 'summary':
        summary(runs); return
    sel = select(runs, a.models, a.backend, a.n, a.region == 'data', a.prescriptions, a.seed)
    doc = dict(args=vars(a), params_csv=cfg['params_csv'], n=len(sel), runs=sel)
    txt = json.dumps(doc, indent=1)
    if a.out:
        Path(a.out).write_text(txt)
    print(f'{len(sel)} runs selected', file=sys.stderr)
    if not a.out:
        print(txt)


if __name__ == '__main__':
    main()
