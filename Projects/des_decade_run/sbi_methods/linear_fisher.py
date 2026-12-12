#!/usr/bin/env python3
"""Linear-Gaussian information of the summary statistics, estimated directly from the simulations (no network).

Around the fiducial cosmology (|Omega_m - 0.3| < dOm, |sigma_8 - 0.8| < ds8), fit the features linearly:
  marginalised:   x = a + B theta + e              (theta = Omega_m, sigma_8; e holds noise AND all nuisance variation)
  nuisance-known: x = a + B theta + D nu + e'      (nu = IA, baryon, h, n_s, Omega_b, m, dz, source-clustering bias;
                                                    IA columns of the other model are zero)
F = B^T C^-1 B with C the residual covariance (Hartlap-corrected).  Reports sigma(Omega_m), sigma(sigma_8), sigma(S_8)
= sqrt(F^-1) for single samples and combinations, so the gain from combining samples can be separated into what
the statistics carry (this estimate) and what a compressor/NPE recovers.  Only non-test simulations are used.

usage: linear_fisher.py [--stats mom2] [--ia mixed|nla|halo] [--dOm 0.06] [--ds8 0.08] [--out file.json]
"""
import argparse
import json

import numpy as np

import sbim

COMBOS = [['DESY6'], ['BFD'], ['SGC'], ['NGC'], ['SGC', 'NGC'], ['DESY6', 'BFD'], ['DESY6', 'SGC', 'NGC'],
          ['BFD', 'SGC', 'NGC'], ['DESY6', 'BFD', 'SGC', 'NGC']]


def fisher(X, th, nu=None):
    A = np.c_[np.ones(len(X)), th] if nu is None else np.c_[np.ones(len(X)), th, nu]
    coef, *_ = np.linalg.lstsq(A, X, rcond=None)
    E = X - A @ coef
    n, p = X.shape
    C = np.cov(E.T) * (n - 1) / (n - A.shape[1])
    Ci = np.linalg.inv(C) * (n - p - 2) / (n - 1)
    B = coef[1:3].T                                      # p x 2
    F = B.T @ Ci @ B
    return np.linalg.inv(F)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stats', nargs='+', default=['mom2'])
    ap.add_argument('--ia', default='mixed')
    ap.add_argument('--dOm', type=float, default=0.06)
    ap.add_argument('--ds8', type=float, default=0.08)
    ap.add_argument('--log', action='store_true', help='use log|x| features')
    ap.add_argument('--out')
    a = ap.parse_args()
    P, ia_nla, sims, tasks = sbim.params()
    sp = sbim.splits()
    keep = np.ones(ia_nla.shape, bool)
    keep[sp['test']] = False
    keep &= sbim.ia_mask(ia_nla, a.ia)
    keep &= (np.abs(P['Omega_m'] - .3) < a.dOm) & (np.abs(P['sigma_8'] - .8) < a.ds8)
    th = np.stack([P['Omega_m'], P['sigma_8']], -1)[keep]
    res = dict(args=vars(a), n_rows=int(keep.sum()), n_sims=int(keep.any(1).sum()), results={})
    for combo in COMBOS:
        X, _, _ = sbim.features(a.stats, combo)
        X = X[keep]
        if a.log:
            X = np.log(np.abs(X) + 1e-30)
        X = (X - X.mean(0)) / X.std(0)
        nu_names = ['A_IA', 'eta_IA', 'IA_a_c', 'IA_eta_c', 'log10_M_c', 'theta_ej', 'eta', 'h', 'n_s', 'Omega_b']
        for s in combo:
            nu_names += [f'{s}:{k}_{b}' for k in ('m', 'bias_sc', 'bias_sc_slope', 'dz') for b in range(4)]
        nu = np.stack([np.nan_to_num(P[n][keep]) for n in nu_names], -1)
        nu = nu[:, nu.std(0) > 0]
        nu = (nu - nu.mean(0)) / nu.std(0)
        out = {}
        raw = np.stack([np.nan_to_num(P[n][keep]) for n in nu_names], -1)
        groups = {'IA': ['A_IA', 'eta_IA', 'IA_a_c', 'IA_eta_c'], 'baryons': ['log10_M_c', 'theta_ej', 'eta'],
                  'h_ns_Ob': ['h', 'n_s', 'Omega_b'], 'm': [n for n in nu_names if ':m_' in n],
                  'dz': [n for n in nu_names if ':dz_' in n], 'source_clustering': [n for n in nu_names if ':bias_sc' in n]}
        cases = [('marginalised', fisher(X, th)), ('nuisance_known', fisher(X, th, nu))]
        for g, gn in groups.items():
            v = raw[:, [nu_names.index(n) for n in gn]]
            v = v[:, v.std(0) > 0]
            if v.shape[1]:
                cases.append((f'known_{g}', fisher(X, th, (v - v.mean(0)) / v.std(0))))
        for lab, cov in cases:
            J = np.array([[.5 * th[:, 1].mean() / np.sqrt(.3 * th[:, 0].mean()), np.sqrt(th[:, 0].mean() / .3)]])
            out[lab] = dict(sigma_Om=float(np.sqrt(cov[0, 0])), sigma_s8=float(np.sqrt(cov[1, 1])),
                            sigma_S8=float(np.sqrt((J @ cov @ J.T)[0, 0])), corr=float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])))
        res['results']['+'.join(combo)] = out
        m, k = out['marginalised'], out['nuisance_known']
        print(f"{'+'.join(combo):22s} marg: Om {m['sigma_Om']:.4f} s8 {m['sigma_s8']:.4f} S8 {m['sigma_S8']:.4f} | "
              f"nuis known: Om {k['sigma_Om']:.4f} s8 {k['sigma_s8']:.4f} S8 {k['sigma_S8']:.4f} | S8 with one group known: " +
              ' '.join(f"{g[6:]} {v['sigma_S8']:.4f}" for g, v in out.items() if g.startswith('known_')), flush=True)
    if a.out:
        sbim.save_json(res, a.out)


if __name__ == '__main__':
    main()
