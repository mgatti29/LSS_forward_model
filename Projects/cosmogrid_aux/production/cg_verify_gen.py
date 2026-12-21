#!/usr/bin/env python3
"""Content verification of one generated CosmoGrid run (cg_aux_v1 stage 1) before it may be marked DONE.

Checks (any failure -> not DONE; a restart regenerates the failing product):
  delta_b_1024_0.npy        (69, 12*1024^2) float32, all finite, differs from 0
  kappa_cmb_2048_{dmo,b0}   (12*2048^2,) float32, all finite, std > 0; b0 != dmo
  halo_lightcone_bary.parquet  readable, > 1000 rows, log_M >= 13000 (M_FoF > 10^13 Msun), finite redshift
  sys_baryo_0.npy           M_c, theta_ej, eta inside the production prior (make_mocks.BARYON_PRIORS)
  mock_noia_b0_r{0-3}_{DESY6,BFD,NGC,SGC}.npy  loadable dicts, tomographic bins 0-3 with finite e1/e2 of equal length
                            (> 1e5 objects), sims_parameters carrying the same M_c/theta_ej/eta as sys_baryo_0
  mocks_done.json           parseable
Usage as a module: problems(out_dir, check_mocks=True) -> list of strings (empty = verified); sizes(out_dir) -> bytes
per product.  CLI: cg_verify_gen.py RUN_DIR [...]  (exit 1 if any run fails).
"""
import json
import sys
from pathlib import Path

import numpy as np

NSHELL, NPIX_LO, NPIX_K = 69, 12*1024**2, 12*2048**2
SAMPLES = ['DESY6', 'BFD', 'NGC', 'SGC']
PRIOR = {'M_c': (10**12.5, 10**15.5), 'theta_ej': (3.0, 10.0), 'eta': (10**-2.0, 10**-0.1)}
CHUNK = 4


def _finite_npy(path, shape, dtype='float32'):
    try:
        a = np.load(path, mmap_mode='r')
    except Exception as e:                                    # truncated / corrupt header
        return f'{path.name}: unreadable ({type(e).__name__}: {e})', None
    if a.shape != shape or a.dtype != np.dtype(dtype):
        return f'{path.name}: shape {a.shape} dtype {a.dtype}, expected {shape} {dtype}', None
    try:
        flat = a.reshape(-1) if a.ndim == 1 else a
        n = len(flat)
        for i in range(0, n, CHUNK if a.ndim > 1 else n):
            if not np.isfinite(flat[i:i + (CHUNK if a.ndim > 1 else n)]).all():
                return f'{path.name}: non-finite values', None
    except Exception as e:                                    # short file behind a valid header
        return f'{path.name}: read error ({type(e).__name__}: {e})', None
    return None, a


def problems(out, check_mocks=True):
    out = Path(out)
    bad = []
    if not (out/'mocks_done.json').exists():
        bad.append('mocks_done.json missing')
    else:
        try:
            json.loads((out/'mocks_done.json').read_text())
        except Exception:
            bad.append('mocks_done.json unparseable')
    e, d = _finite_npy(out/'delta_b_1024_0.npy', (NSHELL, NPIX_LO))
    if e:
        bad.append(e)
    elif not np.any(d[0]):
        bad.append('delta_b_1024_0.npy: first shell identically zero')
    k = {}
    for t in ('dmo', 'b0'):
        e, a = _finite_npy(out/f'kappa_cmb_2048_{t}.npy', (NPIX_K,))
        if e:
            bad.append(e)
        elif not float(np.std(a[::97])) > 0:
            bad.append(f'kappa_cmb_2048_{t}.npy: zero variance')
        else:
            k[t] = a
    if len(k) == 2 and np.array_equal(k['dmo'][::97], k['b0'][::97]):
        bad.append('kappa_cmb b0 identical to dmo')
    try:
        import pyarrow.parquet as pq
        tab = pq.read_table(out/'halo_lightcone_bary.parquet', columns=['log_M', 'redshift'])
        lm, z = tab['log_M'].to_numpy(), tab['redshift'].to_numpy()
        if len(lm) < 1000 or lm.min() < 13000 or not np.isfinite(z.astype(float)).all():
            bad.append(f'halo_lightcone_bary.parquet: {len(lm)} rows, min log_M {lm.min() if len(lm) else None}')
    except Exception as e:
        bad.append(f'halo_lightcone_bary.parquet: unreadable ({type(e).__name__})')
    draw = None
    try:
        draw = {kk: float(v) for kk, v in np.load(out/'sys_baryo_0.npy', allow_pickle=True)[1].items()}
        for p, (lo, hi) in PRIOR.items():
            if not lo*(1 - 1e-9) <= draw[p] <= hi*(1 + 1e-9):
                bad.append(f'sys_baryo_0: {p} = {draw[p]} outside prior')
    except Exception as e:
        bad.append(f'sys_baryo_0.npy: unreadable ({type(e).__name__})')
    if check_mocks:
        for r in range(4):
            for s in SAMPLES:
                f = out/f'mock_noia_b0_r{r}_{s}.npy'
                try:
                    m = np.load(f, allow_pickle=True).item()
                    for b in range(4):
                        e1, e2 = np.asarray(m[b]['e1']), np.asarray(m[b]['e2'])
                        if len(e1) < 100000 or len(e1) != len(e2) or not (np.isfinite(e1).all()
                                                                         and np.isfinite(e2).all()):
                            bad.append(f'{f.name}: bin {b} bad e1/e2')
                            break
                    if draw is not None:
                        sp = m['sims_parameters']
                        if any(abs(float(sp[p]) - draw[p]) > 1e-6*abs(draw[p]) for p in PRIOR):
                            bad.append(f'{f.name}: baryon parameters differ from sys_baryo_0')
                except Exception as e:
                    bad.append(f'{f.name}: unreadable ({type(e).__name__}: {e})')
    return bad


def sizes(out):
    out = Path(out)
    groups = {'delta_b': ['delta_b_1024_0.npy'], 'kappa_cmb': ['kappa_cmb_2048_dmo.npy', 'kappa_cmb_2048_b0.npy'],
              'halo_lightcone': ['halo_lightcone_bary.parquet'],
              'mocks': [f'mock_noia_b0_r{r}_{s}.npy' for r in range(4) for s in SAMPLES]}
    res = {g: sum((out/f).stat().st_size for f in fs if (out/f).exists()) for g, fs in groups.items()}
    res['other'] = sum(p.stat().st_size for p in out.iterdir() if p.is_file()) - sum(res.values())
    return res


if __name__ == '__main__':
    rc = 0
    for d in sys.argv[1:]:
        b = problems(d)
        print(('OK ' if not b else 'BAD ') + d + ('' if not b else ': ' + '; '.join(b[:6])))
        rc |= bool(b)
    sys.exit(rc)
