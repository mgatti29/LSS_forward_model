#!/usr/bin/env python3
"""Linear diagnostics of the mom2 information content (near-fiducial, non-test simulations; no networks).

1. responses: d log(moment) / d(Omega_m, sigma_8) at fixed nuisances (linear fit on all parameters, flagged files
   excluded, Huber regression) for bin-0/bin-3 autos and noise-free crosses; ratio (dOm)/(ds8) is ~1.5-1.9 for a
   lensing signal.  A smaller ratio in a noise-dominated auto = a sigma_8 dependence of the noise level.
2. fisher_subsets: linear Fisher sigma(Om, s8, S8) (all nuisances marginalised) per sample for: all, crosses only,
   autos only, autos <= 6', autos >= 12', all but autos <= 6'.
3. cross_sample: correlation between samples of the log-moment residuals after regressing out all parameters
   (same task); within-simulation vs between-simulation decomposition.
Output: ROOT/diagnostics/mom2_diagnostics.json
"""
import numpy as np
from sklearn.linear_model import HuberRegressor

import sbim
from linear_fisher import fisher

S = ['DESY6', 'BFD', 'SGC', 'NGC']
GLOB = ['A_IA', 'eta_IA', 'IA_a_c', 'IA_eta_c', 'log10_M_c', 'theta_ej', 'eta', 'h', 'n_s', 'Omega_b']


def design(P, keep, names):
    A = np.stack([np.nan_to_num(P[n][keep]) for n in names], -1)
    A = A[:, A.std(0) > 0]
    return (A - A.mean(0)) / A.std(0)


def main():
    P, ia, sims, tasks = sbim.params()
    sp = sbim.splits()
    flg = sbim.flagged_mask()
    base = np.ones(ia.shape, bool)
    base[sp['test']] = False
    base &= (np.abs(P['Omega_m'] - .3) < .06) & (np.abs(P['sigma_8'] - .8) < .08)
    th = np.stack([P['Omega_m'], P['sigma_8']], -1)
    J = np.array([[.5 * .8 / np.sqrt(.09), 1.]])
    out = dict(selection='non-test sims, |Om-0.3|<0.06, |s8-0.8|<0.08', n_rows=int(base.sum()),
               responses={}, fisher_subsets={}, cross_sample={})
    X, lab = {}, {}
    for s in S:
        x, _, l = sbim.features(['mom2'], [s])
        X[s] = x
        lab[s] = [str(v).replace(f'{s}:', '').split('|', 1)[1] for v in l]       # e.g. '0*0|3'
    for s in S:
        nn = GLOB + [f'{s}:{k}_{b}' for k in ('m', 'bias_sc', 'bias_sc_slope', 'dz') for b in range(4)]
        res = {}
        for model, nla in (('nla', True), ('halo', False)):
            keep = base & ~flg & (ia == nla)
            names = [n for n in nn if np.nan_to_num(P[n][keep]).std() > 0]
            A = np.stack([np.nan_to_num(P[n][keep]) for n in names], -1)
            M = np.c_[th[keep], A]
            mu, sd = M.mean(0), M.std(0)
            for f in ['0*0', '1*1', '2*2', '3*3', '0*1', '0*2', '2*3']:
                for scl in (3, 12, 48):
                    z = np.log(np.abs(X[s][keep][:, lab[s].index(f'{f}|{scl}')]))
                    c = HuberRegressor(max_iter=1000).fit((M - mu) / sd, z).coef_ / sd
                    res[f'{model}:{f}|{scl}'] = dict(dOm=float(c[0]), ds8=float(c[1]), ratio=float(c[0] / c[1]))
        out['responses'][s] = res
        nu = design(P, base, nn)
        sub = {'all': lambda f: True,
               'crosses': lambda f: f.split('|')[0].split('*')[0] != f.split('|')[0].split('*')[1],
               'autos': lambda f: f.split('|')[0].split('*')[0] == f.split('|')[0].split('*')[1]}
        sub['autos_le6'] = lambda f: sub['autos'](f) and int(f.split('|')[1]) <= 6
        sub['autos_ge12'] = lambda f: sub['autos'](f) and int(f.split('|')[1]) >= 12
        sub['all_but_autos_le6'] = lambda f: not sub['autos_le6'](f)
        fs = {}
        for k, pred in sub.items():
            idx = [i for i, f in enumerate(lab[s]) if pred(f)]
            Z = np.log(np.abs(X[s][base][:, idx]))
            Z = (Z - Z.mean(0)) / Z.std(0)
            c = fisher(Z, th[base])
            fs[k] = dict(sigma_Om=float(np.sqrt(c[0, 0])), sigma_s8=float(np.sqrt(c[1, 1])),
                         sigma_S8=float(np.sqrt((J @ c @ J.T)[0, 0])), n_features=len(idx))
        out['fisher_subsets'][s] = fs
        print(s, {k: (round(v['sigma_Om'], 4), round(v['sigma_s8'], 4), round(v['sigma_S8'], 4)) for k, v in fs.items()}, flush=True)
    # cross-sample residual correlations
    nn = GLOB + [f'{s}:{k}_{b}' for s in S for k in ('m', 'bias_sc', 'bias_sc_slope', 'dz') for b in range(4)]
    M = np.c_[np.ones(base.sum()), th[base], design(P, base, nn)]
    E = {}
    for s in S:
        Z = np.log(np.abs(X[s][base]))
        c, *_ = np.linalg.lstsq(M, Z, rcond=None)
        E[s] = Z - M @ c
    I, Jt = np.nonzero(base)
    for f in ['0*0|3', '0*0|48', '0*2|24', '1*3|48', '2*3|48', '3*3|3', '3*3|96']:
        i = lab['DESY6'].index(f)
        C = np.corrcoef(np.stack([E[s][:, i] for s in S]))
        d = {f'{S[a]}-{S[b]}': float(C[a, b]) for a in range(4) for b in range(a + 1, 4)}
        en, es = (np.full(ia.shape, np.nan) for _ in range(2))
        en[I, Jt], es[I, Jt] = E['NGC'][:, i], E['SGC'][:, i]
        ok = ~np.isnan(np.nanmean(en, 1))
        mn, ms = np.nanmean(en, 1)[ok], np.nanmean(es, 1)[ok]
        wn, ws = (en - np.nanmean(en, 1, keepdims=True))[ok].ravel(), (es - np.nanmean(es, 1, keepdims=True))[ok].ravel()
        g = ~np.isnan(wn)
        d['NGC-SGC_between_sim'] = float(np.corrcoef(mn, ms)[0, 1])
        d['NGC-SGC_within_sim'] = float(np.corrcoef(wn[g], ws[g])[0, 1])
        out['cross_sample'][f] = d
        print(f, {k: round(v, 2) for k, v in d.items()}, flush=True)
    sbim.save_json(out, sbim.ROOT / 'diagnostics' / 'mom2_diagnostics.json')


if __name__ == '__main__':
    main()
