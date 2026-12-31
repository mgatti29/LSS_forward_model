#!/usr/bin/env python3
"""Section 5 templates (2026-12-31): response template J and covariance of the compressed-Fisher S8-shift diagnostic,
rebuilt WITHOUT the held-out simulations, plus the variants of the robustness tests.

Estimator identical to sc_noise_unified/exp/shift_inputs.py (the template of every published shift: per feature,
weighted least squares Y = c + quadratic(dOm, ds8) + linear in every varied nuisance, w = exp(-dOm^2/2wO^2 - ds8^2/2ws^2)
about (Om0, s80), > 5 sigma_rob outliers refitted out; residuals of the rows with w > 0.3, winsorised, centred,
Ledoit-Wolf to the diagonal; priors = archive spread).  Differences: the rows.
  The historical shiftin_<S>.npz used all 801 archive simulations, including the held-out 'test' (78) and 'fid' (16)
  splits of splits.json.  Here 'test' and 'fid' rows are never read: X.npy inside the (uncompressed) features npz is
  memory-mapped and only the permitted simulations are sliced (the observed x_data.npy is not read either).
Variants (rows = simulations of the listed splits; all tasks of a simulation together):
  clean   comp_train + npe_train + comp_val + npe_val (707 sims), Om0 0.319, s80 0.8155, widths 0.06 / 0.08
  train   comp_train + npe_train only; the comp_val rows are predicted out of sample (template validation, item 3)
  w05/w2  clean, both weight widths x0.5 / x2 (item 4)
  mtng    clean, expansion point at the MTNG cosmology (0.3089, 0.8159) (item 4)
  bootNN  clean, simulations resampled with replacement (template-noise spread), seeds 0..NBOOT-1, no outlier refit
Output: /pscratch/sd/m/mgatti/sc_appendix_tmp/plan31/template/tpl_<S>_<variant>.npz (labels, J [p, F] physical units,
names, psd, cov (LW), lw, nnear; clean also R = winsorised near-row residuals float32 for the covariance variants;
train also Rval = comp_val residuals [rows, F] float32 and the in-sample near-row residuals).
usage: sec5_build.py SAMPLE [NBOOT]"""
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, '/global/u2/m/mgatti/LSS_forward_model/Projects/sc_noise_unified/exp')
from cons_archive import lw_cov  # noqa: E402

FEAT = Path('/global/cfs/cdirs/m5099/des_decade_run_outputs/sbi_methods/v1/features')
SPLITS = Path('/global/cfs/cdirs/m5099/des_decade_run_outputs/sbi_methods/v1/splits.json')
OUT = Path('/pscratch/sd/m/mgatti/sc_appendix_tmp/plan31/template')
OUT.mkdir(parents=True, exist_ok=True)
FILES = {'cumulants': ['k2', 'k3', 'k4'], 'mom2': ['mom2'], 'mom3': ['mom3'], 'pdf': ['pdf'], 'peaks': ['peaks', 'minima'],
         'minkowski': ['V0', 'V1', 'V2']}
S = sys.argv[1]
NBOOT = int(sys.argv[2]) if len(sys.argv) > 2 else 20
T0 = time.time()

sp = json.loads(SPLITS.read_text())
P = np.load(FEAT/'params.npz', allow_pickle=True)
sims = [str(s) for s in P['sims']]
for k in sp['index']:
    assert [sims[i] for i in sp['index'][k]] == list(sp['sims'][k]), k
FORBID = set(sp['index']['test']) | set(sp['index']['fid'])
CLEAN = sorted(set(sp['index']['comp_train'] + sp['index']['npe_train'] + sp['index']['comp_val'] + sp['index']['npe_val']))
TRAIN = sorted(set(sp['index']['comp_train'] + sp['index']['npe_train']))
VAL = sorted(sp['index']['comp_val'])
assert not (FORBID & set(CLEAN)) and len(CLEAN) == 707


def npz_member(path, name):
    """memory map of an uncompressed .npy member of an .npz (only the sliced rows are read)."""
    zf = zipfile.ZipFile(path)
    info = zf.getinfo(name)
    assert info.compress_type == 0
    with open(path, 'rb') as fh:
        fh.seek(info.header_offset)
        h = fh.read(30)
        n, m = int.from_bytes(h[26:28], 'little'), int.from_bytes(h[28:30], 'little')
        off = info.header_offset + 30 + n + m
        fh.seek(off)
        ver = np.lib.format.read_magic(fh)
        shape, fortran, dtype = np.lib.format._read_array_header(fh, ver)
        data = fh.tell()
    return np.memmap(path, dtype=dtype, mode='r', offset=data, shape=shape, order='F' if fortran else 'C')


j = list(P['sets']).index(S)
G, gn = P['G'], list(P['global_names'])
nu = P['S'][:, :, j]
tk = [str(t) for t in P['tasks']]
nt = G.shape[1]


def design(rows, om0, s80, ref=None):
    """design matrix; nuisance columns centred on the rows 'ref' (default: the rows themselves)."""
    ref = rows if ref is None else ref
    g, gr = G[rows], G[ref]
    dOm, ds8 = g[..., gn.index('Omega_m')] - om0, g[..., gn.index('sigma_8')] - s80
    cols, names = [np.ones_like(dOm), dOm, ds8, dOm**2, ds8**2, dOm*ds8], ['c', 'Om', 's8', 'Om2', 's82', 'Oms8']
    for k in range(G.shape[2]):
        if gn[k] in ('Omega_m', 'sigma_8'):
            continue
        x, xr = g[..., k].copy(), gr[..., k].copy()
        if gn[k] == 'M_c':
            x, xr = np.log10(x), np.log10(xr)
        x = np.where(np.isnan(x), np.nanmean(xr), x)
        xr = np.where(np.isnan(xr), np.nanmean(xr), xr)
        if np.std(xr) > 0:
            cols.append(x - xr.mean())
            names.append(gn[k] if gn[k] != 'M_c' else 'log10_M_c')
    for lab_, f in (('task_halo', lambda t: t.startswith('halo')), ('task_b1', lambda t: '_b1_' in t)):
        v = np.array([float(f(t)) for t in tk])
        cols.append(np.broadcast_to(v, dOm.shape) - v.mean())
        names.append(lab_)
    n, nr = nu[rows], nu[ref]
    for a in range(4):
        for t in range(4):
            if np.std(nr[:, :, a, t]) > 0:
                cols.append(n[:, :, a, t] - nr[:, :, a, t].mean())
                names.append(f'{P["per_sample_names"][a]}_{t}')
    X = np.stack([c.ravel() for c in cols], 1)
    return X, names, dOm.ravel(), ds8.ravel()


def fit(X, Y, dOm, ds8, wO, ws, refit=True):
    psd = X.std(0)
    scale = np.where(np.arange(X.shape[1]) == 0, 1.0, psd)
    Xs = X/scale
    w = np.exp(-0.5*((dOm/wO)**2 + (ds8/ws)**2))
    sw = np.sqrt(w)[:, None]
    coef = np.linalg.lstsq(Xs*sw, Y*sw, rcond=None)[0]
    if refit:
        r = Y - Xs @ coef
        mad = 1.4826*np.median(np.abs(r - np.median(r, 0)), 0)
        bad = np.abs(r) > 5*np.where(mad > 0, mad, np.inf)
        for f in np.flatnonzero(bad.any(0)):
            ww = sw[:, 0]*(~bad[:, f])
            coef[:, f] = np.linalg.lstsq(Xs*ww[:, None], Y[:, f]*ww, rcond=None)[0]
    return coef/scale[:, None], psd, w


# features of the permitted simulations only
Ys, labs = {}, []
need = sorted(set(CLEAN))
for fn, fams in FILES.items():
    X = npz_member(FEAT/f'features_{fn}.npz', 'X.npy')
    L = np.array([str(l) for l in np.load(FEAT/f'features_{fn}.npz', allow_pickle=True)['labels'][j]])
    keep = np.array([bool(l) and l.split('|')[0] in fams for l in L])
    Y = np.stack([np.asarray(X[i][:, j, :][:, keep], dtype=np.float64) for i in need])     # (sims, tasks, F)
    ok = np.all(np.isfinite(Y), (0, 1))
    Ys[fn] = Y[..., ok]
    labs.append(L[keep][ok])
    print(S, fn, Ys[fn].shape, f'{time.time() - T0:.0f}s', flush=True)
labels = np.concatenate(labs)
Yall = np.concatenate([Ys[k] for k in FILES], 2)
del Ys
pos = {s: i for i, s in enumerate(need)}


def rows_of(sel):
    return np.array([pos[s] for s in sel])


VARS = {'clean': (CLEAN, 0.319, 0.8155, 0.06, 0.08), 'train': (TRAIN, 0.319, 0.8155, 0.06, 0.08),
        'w05': (CLEAN, 0.319, 0.8155, 0.03, 0.04), 'w2': (CLEAN, 0.319, 0.8155, 0.12, 0.16),
        'mtng': (CLEAN, 0.3089, 0.8159, 0.06, 0.08)}
for v, (sel, om0, s80, wO, ws) in VARS.items():
    rr = rows_of(sel)
    X, names, dOm, ds8 = design(np.array(sel), om0, s80)
    Y = Yall[rr].reshape(len(rr)*nt, -1)
    J, psd, w = fit(X, Y, dOm, ds8, wO, ws)
    r = (Y - X @ J)
    rn = r[w > 0.3]
    rob = 1.4826*np.median(np.abs(rn - np.median(rn, 0)), 0)
    rn = np.clip(rn - np.median(rn, 0), -5*rob, 5*rob)
    rn = rn - rn.mean(0)
    C, a = lw_cov(rn)
    out = dict(labels=labels, J=J, names=np.array(names), psd=psd, cov=C.astype(np.float32), lw=a, nnear=int((w > 0.3).sum()),
               om0=om0, s80=s80, wO=wO, ws=ws, sims=np.array([sims[i] for i in sel]))
    if v == 'clean':
        out['R'] = rn.astype(np.float32)
    if v == 'train':
        out['Rin'] = rn.astype(np.float32)
        vr = rows_of(VAL)
        Xv, nv, dOv, dsv = design(np.array(VAL), om0, s80, ref=np.array(sel))   # train centring
        assert nv == names
        Yv = Yall[vr].reshape(len(vr)*nt, -1)
        out['Rval_raw'] = (Yv - Xv @ J).astype(np.float32)
        out['wval'] = np.exp(-0.5*((dOv/wO)**2 + (dsv/ws)**2))
        out['dval'] = np.stack([dOv, dsv], 1)
    np.savez(OUT/f'tpl_{S}_{v}.npz', **out)
    print(S, v, 'rows', len(Y), 'near', int((w > 0.3).sum()), 'LW', round(a, 4), f'{time.time() - T0:.0f}s', flush=True)

# bootstrap over simulations (template noise), clean variant, no outlier refit
rng = np.random.default_rng(31)
Jb = []
for b in range(NBOOT):
    sel = list(rng.choice(CLEAN, size=len(CLEAN), replace=True))
    X, names, dOm, ds8 = design(np.array(sel), 0.319, 0.8155)
    Y = Yall[rows_of(sel)].reshape(len(sel)*nt, -1)
    J, psd, w = fit(X, Y, dOm, ds8, 0.06, 0.08, refit=False)
    Jb.append(J.astype(np.float32))
X, names, dOm, ds8 = design(np.array(CLEAN), 0.319, 0.8155)
J0, _, _ = fit(X, Yall[rows_of(CLEAN)].reshape(len(CLEAN)*nt, -1), dOm, ds8, 0.06, 0.08, refit=False)
np.savez(OUT/f'tpl_{S}_boot.npz', labels=labels, Jb=np.array(Jb), J0_norefit=J0, names=np.array(names))
print(S, 'boot done', f'{time.time() - T0:.0f}s', flush=True)
