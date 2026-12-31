#!/usr/bin/env python3
"""Sections A/B rerun with the template built ONLY from the 707 non-held-out archive simulations (2026-12-31).

Replaces identical_inputs.py (which projected on the retired 801-simulation shiftin_<S>.npz, test + fid included).
Template: /pscratch/sd/m/mgatti/sc_appendix_tmp/plan31/template/tpl_<S>_clean.npz (sec5_build.py: comp_train +
npe_train + comp_val + npe_val; test / fid rows never read).  Estimator identical to sec5_analysis.py 'clean' rows:
diagonal compression W = J/diag(C), Ledoit-Wolf C, Om / s8 flat, every other nuisance Gaussian with its archive
spread, dS8 = g.dtheta with g at the template expansion point (om0, s80).  Reported for S8 AND Om (sigma units).

Residual sets (nothing re-measured; identical to identical_inputs.py):
  B 'bpref' : data-preferred SC bias, 14 realisations f00-f13, HIST vs lpor_v2 (LPOr[C03]W28)
  B 'b125'  : b = 1.25, s = 0.55, 14 realisations c00, r01-r13, HIST vs WS vs lpor_v2 (LPOr[C03])
  D_r = mean over noise seeds k = 0, 1 of stats(model, k) - stats(rotated observed noise N0x, k)
  |MF_EDGE  : V0/V1/V2 replaced by the edge-corrected V0c/V1c/V2c, projected with the V0/V1/V2 template (approximation)
  T2|m      : Test 2 / panel (a) synthetic catalogues, from resid/resid_<S>.npz (collect_residuals.py, cf_e2e products)
Per set: mean over realisations / sigma, single-realisation scatter, error of the mean.
Output: sc_appendix/sec_ab_707.json"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '/global/u2/m/mgatti/LSS_forward_model/Projects/sc_noise_unified/exp')
from cons_stats_lib import load as load_stats  # noqa: E402

B = Path('/pscratch/sd/m/mgatti/sc_appendix_tmp/plan31')
V0C = Path('/pscratch/sd/m/mgatti/sc_noise_unified/exp/stats_v0c')
CFG = {'DESY6': ('D', ''), 'BFD': ('B', ''), 'NGC': ('N', '_fd3'), 'SGC': ('S', '_fd3')}
SINGLE = ['mom2', 'k2', 'mom3', 'k3', 'k4', 'pdf', 'peaks', 'minima', 'V0', 'V1', 'V2']
GROUPS = {**{s: [s] for s in SINGLE}, 'MF': ['V0', 'V1', 'V2'], 'all': SINGLE,
          'all - V0': [s for s in SINGLE if s != 'V0'], 'all - MF': [s for s in SINGLE if s not in ('V0', 'V1', 'V2')],
          'nocum': [s for s in SINGLE if s not in ('k2', 'k3', 'k4')]}
DROP = ('c', 'Om2', 's82', 'Oms8', 'task_halo', 'task_b1')
R14 = ['c00'] + [f'r{i:02d}' for i in range(1, 14)]
F14 = [f'f{i:02d}' for i in range(14)]


def sets(S):
    c = 'C03' if S in ('NGC', 'SGC') else ''
    return {'bpref': {'HIST': [f'HIST_{d}' for d in F14], 'LPOr': [f'LPOr{c}W28_{d}' for d in F14]},
            'b125': {'HIST': [f'HIST_{d}' for d in R14], 'WS': [f'WS{c}_{d}' for d in R14],
                     'LPOr': [f'LPOr{c}_{d}' for d in R14]}}


class Est:
    def __init__(self, tplfile):
        z = np.load(tplfile, allow_pickle=True)
        self.lab = z['labels']
        self.head = np.array([l.split('|')[0] for l in self.lab])
        self.J, self.C, self.psd = z['J'], z['cov'].astype(np.float64), z['psd']
        self.names = [str(n) for n in z['names']]
        self.use = [i for i, n in enumerate(self.names) if n not in DROP]
        self.nm = [self.names[i] for i in self.use]
        om0 = float(z['om0']) if 'om0' in z.files else None
        s80 = float(z['s80']) if 's80' in z.files else None
        if om0 is None:                                   # retired shiftin template: k2_impact expansion point
            from k2_impact import OM0, S80
            om0, s80 = OM0, S80
        self.g = np.zeros(len(self.nm))
        self.g[self.nm.index('s8')] = np.sqrt(om0/0.3)
        self.g[self.nm.index('Om')] = s80/(2*np.sqrt(0.3*om0))
        self.prior = np.array([0.0 if n in ('Om', 's8') else 1/self.psd[i]**2 for n, i in zip(self.nm, self.use)])

    def shifts(self, sel, Ds):
        Ju = self.J[self.use][:, sel]
        W = Ju/np.diag(self.C)[sel][None]
        Jt = W @ Ju.T
        Ct = W @ self.C[np.ix_(sel, sel)] @ W.T
        Cti = np.linalg.inv(Ct)
        F = Jt.T @ Cti @ Jt + np.diag(self.prior)
        Fi = np.linalg.inv(F)
        A = -Fi @ Jt.T @ Cti @ W
        rows = {'S8': self.g, 'Om': np.eye(len(self.nm))[self.nm.index('Om')]}
        out = {}
        for k, r in rows.items():
            sig = float(np.sqrt(r @ Fi @ r))
            out[k] = (np.array([r @ A @ d[sel] for d in Ds])/sig, sig)
        return out


def summ(z):
    n = len(z)
    return dict(mean=float(z.mean()), std=float(z.std(ddof=1)), err=float(z.std(ddof=1)/np.sqrt(n)),
                per_realisation=np.round(z, 4).tolist())


def run(tplname='clean'):
    out = {'template': tplname}
    for S, (P, fs) in CFG.items():
        tf = (B/'template'/f'tpl_{S}_clean.npz') if tplname == 'clean' else \
            Path('/pscratch/sd/m/mgatti/sc_noise_unified/exp/osr/val/retired_801sim_template')/f'shiftin_{S}.npz'
        E = Est(tf)
        lab, head = E.lab, E.head
        mf = np.isin(head, ['V0', 'V1', 'V2'])

        def v0c(k, label):
            f = V0C/f'k{k}'/label/'stats_data_b0_r0.npz'
            if not f.exists():
                return None
            z = np.load(f)
            d = dict(zip([str(l).replace('V0c|', 'V0|').replace('V1c|', 'V1|').replace('V2c|', 'V2|')
                          for l in z[f'{S}/minkowski_corrected/labels']], z[f'{S}/minkowski_corrected/values']))
            return np.array([d.get(l, np.nan) for l in lab])

        def vec(label, k, edge=False):
            o = load_stats(k, label, S)
            if o is None:
                return None
            d = dict(zip(*o))
            v = np.array([d.get(l, np.nan) for l in lab])
            if edge:
                e = v0c(k, label)
                if e is None:
                    return None
                v[mf] = e[mf]
            return v
        out[S] = {}
        for edge in (False, True):
            ref = [vec(f'cf-{P}_N0x{fs}', k, edge) for k in range(2)]
            if any(r is None for r in ref):
                continue
            for sname, methods in sets(S).items():
                per = {}
                for m, labels in methods.items():
                    D = []
                    for l in labels:
                        v = [vec(f'cf-{P}_{l}{fs}', k, edge) for k in range(2)]
                        if any(x is None for x in v):
                            break
                        D.append(np.mean([v[k] - ref[k] for k in range(2)], 0))
                    if len(D) == 14:
                        per[m] = np.array(D)
                if len(per) < 2:
                    continue
                fin = np.all([np.isfinite(per[m]).all(0) for m in per], 0) & np.isfinite(np.diag(E.C))
                key = sname + ('|MF_EDGE' if edge else '')
                res = {}
                for g, fams in GROUPS.items():
                    sel = np.isin(head, fams) & fin
                    row = {'n_features': int(sel.sum())}
                    zz = {m: E.shifts(sel, per[m]) for m in per}
                    for par in ('S8', 'Om'):
                        row[par] = {m: summ(zz[m][par][0]) for m in per}
                        row[par]['LPOr-HIST'] = summ(zz['LPOr'][par][0] - zz['HIST'][par][0])
                        row[par]['sigma'] = zz['LPOr'][par][1]
                    res[g] = row
                out[S][key] = res
                print(tplname, S, key, ' '.join(f"{m} S8 {res['all']['S8'][m]['mean']:+.2f} Om {res['all']['Om'][m]['mean']:+.2f}"
                                                for m in per), flush=True)
        # Test 2 / panel (a): synthetic catalogues (truth known)
        z = np.load(B/'resid'/f'resid_{S}.npz', allow_pickle=True)
        ix = {l: i for i, l in enumerate(z['labels'])}
        p = np.array([ix.get(l, -1) for l in lab])
        T2 = {}
        for m in ('LPOr', 'HIST', 'oracle', 'WS'):
            if f'T2|{m}' in z.files:
                M = np.full((z[f'T2|{m}'].shape[0], len(lab)), np.nan)
                M[:, p >= 0] = z[f'T2|{m}'][:, p[p >= 0]]
                T2[m] = M
        fin = np.all([np.isfinite(v).all(0) for v in T2.values()], 0) & np.isfinite(np.diag(E.C))
        res = {}
        for g, fams in GROUPS.items():
            sel = np.isin(head, fams) & fin
            zz = {m: E.shifts(sel, T2[m]) for m in T2}
            res[g] = {par: {**{m: summ(zz[m][par][0]) for m in T2}, 'sigma': zz['LPOr'][par][1]} for par in ('S8', 'Om')}
            res[g]['n_features'] = int(sel.sum())
        out[S]['T2'] = res
        print(tplname, S, 'T2', ' '.join(f"{m} S8 {res['all']['S8'][m]['mean']:+.2f} Om {res['all']['Om'][m]['mean']:+.2f}"
                                          for m in T2), flush=True)
    return out


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'clean'
    o = run(which)
    name = 'sec_ab_707.json' if which == 'clean' else 'sec_ab_retired801.json'
    Path(__file__).with_name(name).write_text(json.dumps(o, indent=1))
