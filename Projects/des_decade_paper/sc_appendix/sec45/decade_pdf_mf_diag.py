#!/usr/bin/env python3
"""Diagnostic of the DECADE Test-1 PDF and Minkowski Omega_m pulls (2026-12-31).

Same estimator and template as sec5_analysis 'clean' (707 non-held-out simulations; sec_ab_707.Est) and the same MTNG ->
production mapping as map_mtng.py (fractional rule with sigma-rule guard, and the pure sigma rule).  Extra MTNG models,
all measured on the same matter, truth positions and Gaussian seeds (paired):
  T1  prodv04_c1_fit  production lpor_v2 at the refitted b (Test 1)
  C1  prodv04_c1      production lpor_v2 at the clustering b
  KM  slope_pois      kurtosis-matched noise (the rejected higher-moment-matched model, same b as C1)
  FL  truth_shift500  truth with independent noise seeds (floor)
Linear decomposition: for one family group, the pull of D restricted to a subset of elements (tomographic bin, scale,
threshold range) with the group's template; subsets sum to the group total.
usage: decade_pdf_mf_diag.py -> sec45/decade_pdf_mf_diag.json"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent/'mtng_prod'))
from sec_ab_707 import Est  # noqa: E402
import prod_stats_mtng as P  # noqa: E402

B = Path('/pscratch/sd/m/mgatti/sc_appendix_tmp/plan31')
SCALES = ['3', '6', '12', '24', '48', '96', '192']
MODELS = {'T1': 'prodv04_c1_fit', 'C1': 'prodv04_c1', 'KM': 'slope_pois', 'FL': 'truth_shift500', 'T3': 'nosc'}
CASES = {'NGC': 'DECADE', 'SGC': 'DECADE', 'DESY6': 'DES'}
GROUPS = {'pdf': ['pdf'], 'V0': ['V0'], 'V1': ['V1'], 'V2': ['V2'], 'MF': ['V0', 'V1', 'V2'], 'k4': ['k4'],
          'peaks': ['peaks'], 'mom3': ['mom3'], 'prod_full': ['mom2', 'mom3', 'peaks', 'minima', 'pdf', 'V0', 'V1', 'V2'],
          'all': ['mom2', 'k2', 'mom3', 'k3', 'k4', 'pdf', 'peaks', 'minima', 'V0', 'V1', 'V2']}


def load(case, tag):
    v, lab = [], None
    for p in range(2):
        d = P.ev.paths(case)['evals']/tag/f'patch{p}'/'noisy'
        a, b = np.load(d/'prodstats.npz'), np.load(d/'prodstats_xbin.npz')
        v.append(np.concatenate([a['values'], b['values']], 1))
        lab = np.concatenate([a['labels'], b['labels']])
    return np.array(v), [str(x) for x in lab]


def truth_sigma(case):
    out = []
    for p in range(2):
        d = P.ev.paths(case)['evals']/'truth_noisy'/f'patch{p}'/'noisy'
        a, b = np.load(d/'prodstats.npz'), np.load(d/'prodstats_xbin.npz')
        loo = np.concatenate([a['loo'], b['loo']], 1).mean(0)
        dd = loo - loo.mean(-1, keepdims=True)
        n = dd.shape[-1]
        out.append(((dd**2).sum(-1)*(n - 1)/n)/4)
    return np.sqrt(np.sum(out, 0))


def mtng_key(fam, combo, scale, idx):
    ri = P.RI[SCALES.index(scale)]
    where = f'bin{combo[0]}' if len(combo) == 1 else 'c' + ''.join(map(str, combo))
    if fam in ('k2', 'k3', 'k4'):
        return f'CUM|{fam}|{where}|r{ri}'
    if fam in ('mom2', 'mom3'):
        return f'MOM|{"".join(map(str, combo))}|r{ri}'
    if fam == 'pdf':
        return f'PDF|{idx}|{where}|r{ri}'
    if fam in ('peaks', 'minima'):
        return f'{"PK" if fam == "peaks" else "MN"}|{idx}|{where}|r{ri}'
    return f'MF|{fam}|{idx}|{where}|r{ri}'


def element_meta(labels):
    fam, combo, scale, idx = [], [], [], []
    for l in labels:
        parts = l.split('|')
        f = parts[0]
        sep = '*' if f in ('mom2', 'mom3') else '+'
        c = tuple(sorted(int(x.split(':')[1]) for x in parts[1].split(sep)))
        i = parts[3] if len(parts) > 3 else ''
        if f in ('V0', 'V1', 'V2'):
            i = str(int(np.argmin(np.abs(np.linspace(-3.5, 3.5, 14) - float(i)))))
        fam.append(f), combo.append(c), scale.append(parts[2]), idx.append(i)
    return fam, combo, scale, idx


def pulls(E, sel, D):
    o = E.shifts(sel, D)
    return {k: dict(shift=float(v[0].mean()), err=float(v[0].std(ddof=1)/np.sqrt(len(v[0])))) for k, v in o.items()}


def main():
    res = {}
    for S, case in CASES.items():
        E = Est(B/'template'/f'tpl_{S}_clean.npz')
        z = np.load(B/'template'/f'tpl_{S}_clean.npz', allow_pickle=True)
        labels = E.lab
        names = [str(n) for n in z['names']]
        mu = z['J'][names.index('c')]
        sigp = np.sqrt(np.diag(E.C))
        fam, combo, scale, idx = element_meta(labels)
        fam = np.array(fam)
        tv, tl = load(case, 'truth_noisy')
        tix = {l: i for i, l in enumerate(tl)}
        pos = np.array([tix[mtng_key(f, c, s, i)] for f, c, s, i in zip(fam, combo, scale, idx)])
        tm, ts = tv.mean((0, 1))[pos], truth_sigma(case)[pos]
        dead = ts <= 0
        ts = np.where(dead, 1.0, ts)
        guard = (np.abs(tm) < 3*ts) & ~dead
        Ds = {}
        for m, tag in MODELS.items():
            mv, ml = load(case, tag)
            assert ml == tl
            dlt = (mv - tv)[..., pos].reshape(8, -1)
            sig_rule = np.where(dead[None], 0.0, dlt/ts*sigp)
            Ds[f'{m}|frac'] = np.where(guard[None] | dead[None], sig_rule, dlt/np.where(guard | dead, 1.0, tm)*mu)
            Ds[f'{m}|sigma'] = sig_rule
        fin = np.isfinite(np.diag(E.C)) & np.all([np.isfinite(d).all(0) for d in Ds.values()], 0)
        single = np.array([len(c) == 1 for c in combo])
        binof = np.array([c[0] if len(c) == 1 else -1 for c in combo])
        out = {'guard_fraction_by_family': {f: float(guard[fam == f].mean()) for f in GROUPS['all']},
               'groups': {}, 'decomposition': {}}
        for g, fams in GROUPS.items():
            sel = np.isin(fam, fams) & fin
            out['groups'][g] = {k: pulls(E, sel, D) for k, D in Ds.items()}
        # decomposition of the pdf and MF Om pulls of T1 (and KM) by bin, scale and threshold position
        for g in ('pdf', 'V0', 'V1', 'V2', 'MF'):
            sel = np.isin(fam, GROUPS[g]) & fin
            dec = {}
            for m in ('T1|frac', 'T1|sigma', 'KM|frac', 'C1|frac', 'FL|frac'):
                D = Ds[m]
                parts = {}
                for t in range(4):
                    parts[f'bin{t}'] = single & (binof == t)
                parts['cross-bin'] = ~single
                for s in SCALES:
                    parts[f'scale{s}'] = np.array([x == s for x in scale])
                if g == 'pdf':
                    ii = np.array([int(x) if x.isdigit() else -1 for x in idx])
                    parts['tails (bins 0-4, 15-19)'] = (ii <= 4) | (ii >= 15)
                    parts['core (bins 5-14)'] = (ii >= 5) & (ii <= 14)
                else:
                    ii = np.array([int(x) if x.isdigit() else -1 for x in idx])
                    parts['|nu|>2 (thr idx 0-3, 10-13)'] = (ii <= 3) | (ii >= 10)
                    parts['|nu|<=2'] = (ii >= 4) & (ii <= 9)
                row = {}
                for pname, msk in parts.items():
                    Dm = np.where(msk[None], D, 0.0)
                    row[pname] = pulls(E, sel, Dm)['Om']['shift']
                row['total'] = pulls(E, sel, D)['Om']['shift']
                dec[m] = row
            out['decomposition'][g] = dec
        res[S] = out
        gg = out['groups']
        print(S, ' '.join(f"{g}: T1 {gg[g]['T1|frac']['Om']['shift']:+.2f}±{gg[g]['T1|frac']['Om']['err']:.2f} "
                          f"sig {gg[g]['T1|sigma']['Om']['shift']:+.2f} C1 {gg[g]['C1|frac']['Om']['shift']:+.2f} "
                          f"KM {gg[g]['KM|frac']['Om']['shift']:+.2f} FL {gg[g]['FL|frac']['Om']['shift']:+.2f} |"
                          for g in ('pdf', 'V0', 'V1', 'V2', 'MF', 'k4', 'prod_full', 'all')), flush=True)
    (HERE/'decade_pdf_mf_diag.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
