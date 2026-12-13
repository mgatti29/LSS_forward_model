#!/usr/bin/env python3
"""Significance of observed-data posterior shifts between two inference runs, calibrated on matched held-out
simulations (exploratory; the data are never used to choose anything).

For runs A and B evaluated on the SAME test rows (identical splits), the shift of the posterior means
Delta = mean_A - mean_B is computed for every test row and for the observed data.  The test rows give the null
distribution of Delta (the mocks are the model; their correlation between statistics/samples, prior pulls and network
noise are all included): mu, Sigma from the test rows, T = (Delta - mu)^T Sigma^-1 (Delta - mu), and
p = fraction of test rows with T >= T_data.  Per-parameter z = (Delta_data - mu)/sd and its empirical two-sided p.

Cosmology runs (infer.py): parameters (Omega_m, S_8).  Nuisance runs (infer_nuis.py): any group, its parameters.

usage: shifts.py --pairs-file FILE --out NAME      FILE lines:  label | kind(cos|nuis:<group>) | runA | runB
"""
import argparse
import json

import numpy as np

import sbim


def cos_run(name):
    d = np.load(sbim.ROOT / 'infer' / name.replace('|', '++') / 'rows.npz')
    x = np.load(sbim.ROOT / 'infer' / name.replace('|', '++') / 'data_samples.npy')
    xd = np.c_[x, x[:, 1] * np.sqrt(x[:, 0] / .3)]
    m = d['test_mean']
    return np.c_[m[:, 0], m[:, 2]], np.r_[xd[:, 0].mean(), xd[:, 2].mean()], d['test_sim'] * 100 + d['test_task'], \
        ['Omega_m', 'S_8']


def nuis_run(name, group):
    g = group.replace(':', '_')
    base = sbim.ROOT / 'stats_v1' / 'nuis' / name
    t = np.load(base / f'test_{g}.npz')
    dsm = np.load(base / f'data_samples_{g}.npz')
    return t['mean'], dsm['samples'].mean(0), t['sim'] * 100 + t['task'], list(dsm['names'])


def shift(A, B):
    ma, da, ka, names = A
    mb, db, kb, _ = B
    assert np.array_equal(ka, kb), 'test rows differ'
    D = ma - mb
    dd = da - db
    mu, S = D.mean(0), np.cov(D.T)
    Si = np.linalg.pinv(np.atleast_2d(S))
    T = np.einsum('ij,jk,ik->i', D - mu, Si, D - mu)
    Td = float((dd - mu) @ Si @ (dd - mu))
    sd = D.std(0)
    z = (dd - mu) / sd
    pz = [float(np.mean(np.abs(D[:, j] - mu[j]) >= abs(dd[j] - mu[j]))) for j in range(len(mu))]
    return dict(params=names, delta_data=dd.tolist(), null_mean=mu.tolist(), null_sd=sd.tolist(), z=z.tolist(),
                p_param=pz, T_data=Td, p=float(np.mean(T >= Td)), n_null=int(len(T)),
                corr_AB_test=[float(np.corrcoef(ma[:, j], mb[:, j])[0, 1]) for j in range(len(mu))])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pairs-file', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    res, lines = [], []
    for line in open(a.pairs_file):
        if not line.strip() or line.startswith('#'):
            continue
        lab, kind, ra, rb = [x.strip() for x in line.split('|')]
        try:
            if kind == 'cos':
                A, B = cos_run(ra), cos_run(rb)
            else:
                g = kind.split(':', 1)[1]
                A, B = nuis_run(ra, g), nuis_run(rb, g)
            r = shift(A, B)
        except (FileNotFoundError, KeyError, AssertionError) as e:
            lines.append(f'{lab}: FAILED {e}')
            continue
        r.update(label=lab, kind=kind, A=ra, B=rb)
        res.append(r)
        zs = ' '.join(f'{n}:{z:+.2f}' for n, z in zip(r['params'], r['z']))
        lines.append(f'{lab:60s} p={r["p"]:.3f} T={r["T_data"]:.2f} | {zs}')
    out = sbim.ROOT / 'stats_v1' / f'shifts_{a.out}'
    sbim.save_json(res, str(out) + '.json')
    open(str(out) + '.txt', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
