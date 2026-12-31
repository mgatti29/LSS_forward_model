#!/usr/bin/env python3
"""Extension of the Hypatia cosmology-validation sample: matched TF / CLASS pairs inside BOTH emulator domains.

Purpose: separate the TF/CLASS (neutrino-prescription / normalisation) offset from emulator cosmology dependence.
Every selected run lies inside the EE2 and GokuEmu-W boxes (nbval_select.in_box), in the data region
(0.72 < S8 < 0.86, 0.22 < Omega_m < 0.40) and is a production large box (1250 Mpc/h, 1350^3).
Pairs: each CLASS run is matched without replacement to the nearest TF run in standardised
(Omega_m, sigma8, w0, wa, h, n_s, Omega_b, sum m_nu), with sum m_nu weighted x3 (the neutrino-mass test needs the
pair at the same mass).  LCDM TF runs may pair with wCDM CLASS runs (there is no LCDM CLASS suite).  The pairs are
then ranked by a farthest-point ordering in (sum m_nu, sigma8, Omega_m, w0) seeded at the closest pair, so any prefix
of the list spans the parameter range; give the Hypatia session the list and take it in order.  Runs already
measured (out/hyp_*.npz) are excluded.  Up to 3 alternates per pair (next-nearest TF) are listed in case a run is
unavailable.  Deterministic: same catalogue -> same list.

  python nbval_select_pairs.py --n_pairs 16 --n_w0wa 4 --out <workdir>/hypatia_extension_pairs.json
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nbval_config as C                      # noqa: E402
import nbval_select as S                      # noqa: E402

KEYS = ('Omega_m', 'sigma8', 'w0', 'wa', 'h', 'n_s', 'Omega_b', 'sum_mnu')
WEIGHT = dict(sum_mnu=3.0)


def eligible(r):
    return (S.in_box(r, 'ee2')[0] and S.in_box(r, 'goku-W')[0] and S.in_region(r)
            and r['dBoxSize'] == 1250.0 and r['nGrid'] == 1350)


def pair_up(cls, tf, scale):
    w = np.array([WEIGHT.get(k, 1.0) for k in KEYS])
    Xc = np.array([[r[k] for k in KEYS] for r in cls])/scale*w
    Xt = np.array([[r[k] for k in KEYS] for r in tf])/scale*w
    D = np.linalg.norm(Xc[:, None] - Xt[None], axis=2)
    pairs, used = [], set()
    for i, j in sorted(((i, int(np.argmin(D[i]))) for i in range(len(cls))), key=lambda t: D[t[0], t[1]]):
        order = [j_ for j_ in np.argsort(D[i]) if j_ not in used]
        if not order:
            continue
        j = order[0]
        used.add(j)
        pairs.append(dict(CLASS=cls[i], TF=tf[j], dist=float(D[i, j]),
                          alternates=[tf[a] for a in order[1:4]]))
    return pairs


def spread_order(pairs, n):
    if not pairs:
        return []
    X = np.array([[0.5*(p['CLASS'][k] + p['TF'][k]) for k in ('sum_mnu', 'sigma8', 'Omega_m', 'w0')] for p in pairs])
    sd = X.std(0); sd[sd == 0] = 1
    X = (X - X.mean(0))/sd
    d = np.array([p['dist'] for p in pairs])
    idx = [int(np.argmin(d))]
    dmin = np.linalg.norm(X - X[idx[0]], axis=1)
    while len(idx) < min(n, len(pairs)):
        # farthest point, ties broken towards better-matched pairs
        j = int(np.argmax(dmin - 0.05*d))
        idx.append(j)
        dmin = np.minimum(dmin, np.linalg.norm(X - X[j], axis=1))
    return [pairs[i] for i in idx]


def brief(r):
    return dict(suite=r['suite'], run=r['run'], cosmo_model=r['cosmo_model'], prescription=r['neutrino_prescription'],
                **{k: r[k] for k in KEYS + ('S8', 'A_s')})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=None)
    ap.add_argument('--n_pairs', type=int, default=16, help='wCDM-CLASS x (LCDM|wCDM)-TF pairs')
    ap.add_argument('--n_w0wa', type=int, default=4, help='w0waCDM CLASS x TF pairs')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    cfg = C.load(a.config)
    runs = S.read_runs(cfg)
    od = Path(C.need(cfg, 'workdir'))/'out'
    done = {tuple(Path(f).stem.split('_', 2)[1:]) for f in glob.glob(str(od/'hyp_*.npz'))}
    pool = [r for r in runs if eligible(r) and (r['suite'], r['run']) not in done]
    scale = np.array([np.std([r[k] for r in pool]) or 1. for k in KEYS])
    out = dict(params_csv=cfg['params_csv'], criteria='inside EE2 and GokuEmu-W boxes, data region, 1250 Mpc/h 1350^3',
               excluded_already_measured=sorted('/'.join(d) for d in done), match_keys=list(KEYS), weights=WEIGHT,
               tiers=[])
    for name, cm_c, cm_t, n in (('wCDM CLASS x LCDM/wCDM TF', ('wCDM',), ('LCDM', 'wCDM'), a.n_pairs),
                                ('w0waCDM CLASS x w0waCDM TF', ('w0waCDM',), ('w0waCDM',), a.n_w0wa)):
        cls = [r for r in pool if r['neutrino_prescription'] == 'CLASS' and r['cosmo_model'] in cm_c]
        tf = [r for r in pool if r['neutrino_prescription'] == 'TF' and r['cosmo_model'] in cm_t]
        sel = spread_order(pair_up(cls, tf, scale), n)
        out['tiers'].append(dict(name=name, n_class_pool=len(cls), n_tf_pool=len(tf), pairs=[
            dict(rank=i + 1, dist=p['dist'], CLASS=brief(p['CLASS']), TF=brief(p['TF']),
                 alternates_TF=[brief(x) for x in p['alternates']]) for i, p in enumerate(sel)]))
        print(f'== {name}: pool CLASS {len(cls)}, TF {len(tf)}; {len(sel)} pairs')
        for i, p in enumerate(sel):
            c, t = p['CLASS'], p['TF']
            print(f'{i + 1:2d} d={p["dist"]:.2f}  CLASS {c["suite"]}/{c["run"]:7s} TF {t["suite"]}/{t["run"]:7s} '
                  f'| Om {c["Omega_m"]:.3f}/{t["Omega_m"]:.3f} s8 {c["sigma8"]:.3f}/{t["sigma8"]:.3f} '
                  f'w0 {c["w0"]:+.2f}/{t["w0"]:+.2f} wa {c["wa"]:+.2f}/{t["wa"]:+.2f} '
                  f'mnu {c["sum_mnu"]:.3f}/{t["sum_mnu"]:.3f}')
    txt = json.dumps(out, indent=1)
    if a.out:
        Path(a.out).write_text(txt)


if __name__ == '__main__':
    main()
