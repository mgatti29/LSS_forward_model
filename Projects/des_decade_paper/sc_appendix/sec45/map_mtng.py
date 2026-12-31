#!/usr/bin/env python3
"""Section 4 (A): MTNG SC residuals mapped onto the production data-vector space (2026-12-31; approximation, labelled).

The MTNG tests (Test 1: production lpor_v2 at the refitted b vs the MTNG truth; Test 3: production branch at b = 0, i.e.
no SC, vs the truth; floor: truth with independent noise seeds) are measured with the production estimators on the
MTNG patches (prod_stats_mtng.py singles + prod_stats_xbin.py cross-bin combinations and moments), not on the survey
geometry.  Mapping per archive feature (family, combination, scale index, bin/threshold index) -> the MTNG element with
the same family, the same bin combination (DES bin t <-> MTNG bin t), the same scale rank (7 production top hats <->
the 7 closest MTNG radii) and the same bin/threshold index:
  elements whose truth jackknife variance is zero (empty histogram bins on MTNG) get D = 0 (fraction reported)
  frac   D_prod = (model - truth)/<truth> x mu_prod  (mu_prod = template intercept at the fiducial, clean template);
         elements with |<truth>| < 3 sigma_MTNG(<truth>) use the sigma rule instead (guard against ratios of ~0)
  sigma  D_prod = (model - truth)/sigma_MTNG x sigma_prod  (sigma_MTNG = truth jackknife of the two-patch mean,
         sigma_prod = sqrt(diag) of the clean archive covariance)
Residuals per (patch, draw) (2 x 4 paired values; same matter, truth positions and Gaussian seeds for model and truth),
noisy maps.  Family map: k2/k3/k4 <- CUM, mom2/mom3 <- MOM (singles: same-bin products), pdf <- PDF bins 0-19, peaks
<- PK, minima <- MN, V0/V1/V2 <- MF (historical estimator, as the archive).
Samples: DESY6 <- DES-like (lambda = 24) c = 1 tags; BFD <- DES-like with BFD c = 3 (prodv04_c3_fit; no-SC and floor
from the c = 1 tags: at b = 0 there is no SC term); NGC, SGC <- DECADE-like (lambda = 13).
usage: map_mtng.py -> /pscratch/sd/m/mgatti/sc_appendix_tmp/plan31/map/map_<S>.npz (labels, '<test>|<rule>' [8, F])"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '/global/u2/m/mgatti/LSS_forward_model/Projects/des_decade_paper/sc_appendix/mtng_prod')
import prod_stats_mtng as P  # noqa: E402

B = Path('/pscratch/sd/m/mgatti/sc_appendix_tmp/plan31')
OUT = B/'map'
OUT.mkdir(parents=True, exist_ok=True)
SCALES = ['3', '6', '12', '24', '48', '96', '192']
TESTS = {'DESY6': ('DES', {'T1': 'prodv04_c1_fit', 'T3': 'nosc', 'FL': 'truth_shift500', 'OLD': 'old'}),
         'BFD': ('DES', {'T1': 'prodv04_c3_fit', 'T3': 'nosc', 'FL': 'truth_shift500'}),
         'NGC': ('DECADE', {'T1': 'prodv04_c1_fit', 'T3': 'nosc', 'FL': 'truth_shift500', 'OLD': 'old'}),
         'SGC': ('DECADE', {'T1': 'prodv04_c1_fit', 'T3': 'nosc', 'FL': 'truth_shift500', 'OLD': 'old'})}


def load(case, tag):
    """values [patch, draw, F] and labels (singles + cross-bin), noisy."""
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
        loo = np.concatenate([a['loo'], b['loo']], 1).mean(0)            # draws averaged
        dd = loo - loo.mean(-1, keepdims=True)
        n = dd.shape[-1]
        out.append(((dd**2).sum(-1)*(n - 1)/n)/4)                          # two-patch mean variance contribution
    return np.sqrt(np.sum(out, 0))


def mtng_key(fam, combo, scale, idx):
    """archive (family, combo tuple, scale arcmin, index string) -> MTNG label."""
    ri = P.RI[SCALES.index(scale)]
    single = len(combo) == 1
    where = f'bin{combo[0]}' if single else 'c' + ''.join(map(str, combo))
    if fam in ('k2', 'k3', 'k4'):
        return f'CUM|{fam}|{where}|r{ri}'
    if fam in ('mom2', 'mom3'):
        return f'MOM|{"".join(map(str, combo))}|r{ri}'
    if fam == 'pdf':
        return f'PDF|{idx}|{where}|r{ri}'
    if fam in ('peaks', 'minima'):
        return f'{"PK" if fam == "peaks" else "MN"}|{idx}|{where}|r{ri}'
    if fam in ('V0', 'V1', 'V2'):
        return f'MF|{fam}|{idx}|{where}|r{ri}'
    raise KeyError(fam)


for S, (case, tests) in TESTS.items():
    T = np.load(B/'template'/f'tpl_{S}_clean.npz', allow_pickle=True)
    labels = T['labels']
    names = list(T['names'])
    mu = T['J'][names.index('c')]
    sigp = np.sqrt(np.diag(T['cov']).astype(float))
    tv, tl = load(case, 'truth_noisy')
    tix = {l: i for i, l in enumerate(tl)}
    tmean = tv.mean((0, 1))
    tsig = truth_sigma(case)
    pos = np.full(len(labels), -1)
    for i, l in enumerate(labels):
        parts = l.split('|')
        fam = parts[0]
        sep = '*' if fam in ('mom2', 'mom3') else '+'
        combo = tuple(int(x.split(':')[1]) for x in parts[1].split(sep))
        scale = parts[2]
        idx = parts[3] if len(parts) > 3 else ''
        if fam in ('V0', 'V1', 'V2'):
            thr = np.linspace(-3.5, 3.5, 14)
            idx = str(int(np.argmin(np.abs(thr - float(idx)))))
        if fam in ('mom2', 'mom3'):
            combo = tuple(sorted(combo))
        pos[i] = tix.get(mtng_key(fam, combo, scale, idx), -1)
    assert np.all(pos >= 0), [labels[i] for i in np.flatnonzero(pos < 0)[:10]]
    out = {'labels': labels}
    tm, ts = tmean[pos], tsig[pos]
    dead = ts <= 0                         # elements with no truth jackknife variance (empty histogram bins): D = 0
    ts = np.where(dead, 1.0, ts)
    guard = (np.abs(tm) < 3*ts) & ~dead
    out_dead = dead
    out['guard_fraction'] = np.array(guard.mean())
    out['dead_fraction'] = np.array(dead.mean())
    for name, tag in tests.items():
        mv, ml = load(case, tag)
        assert ml == tl
        dlt = (mv - tv)[..., pos].reshape(8, -1)                             # (patch x draw, F)
        sig_rule = np.where(dead[None], 0.0, dlt/ts*sigp)
        frac_rule = np.where(guard[None] | dead[None], sig_rule, dlt/np.where(guard | dead, 1.0, tm)*mu)
        out[f'{name}|frac'] = frac_rule
        out[f'{name}|sigma'] = sig_rule
        ok = ~guard & ~dead
        print(S, name, tag, 'rms frac residual %.4f' % np.sqrt(np.mean((dlt.mean(0)[ok]/tm[ok])**2)),
              'rms Delta/sigma_MTNG %.3f' % np.sqrt(np.mean((dlt.mean(0)[~dead]/ts[~dead])**2)), flush=True)
    np.savez(OUT/f'map_{S}.npz', **out)
    print(S, 'guard fraction %.3f' % guard.mean(), 'no-variance elements %.3f' % dead.mean(), flush=True)
