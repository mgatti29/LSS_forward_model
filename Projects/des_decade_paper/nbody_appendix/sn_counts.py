#!/usr/bin/env python3
"""Realised particle counts of the low-z shells (z_eff < 0.15) of every Gower St Fiducial run used in the appendix,
and the per-run, per-bin noise factor  F_a = sum_j A_aj^2 / N_j(actual)  /  sum_j A_aj^2 / N_j(expected)
(actual counts for z_eff < 0.15 from particles_<step>_4096.parquet, expected n_bar x shell volume elsewhere, as
validated on run 1: mid/high-z shells hold the expected count to <= 1 %).

The Poisson noise of a kappa map is white with the same chain window in every shell, so F_a is l-independent; the
measured Poisson realisations of run 1 (sn_measure.py) agree with the actual-count model to 0.1-0.3 %.
Output: <workdir>/shot_noise_validation/noise_factors.json
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nbval_config as C   # noqa: E402

ZMAX = 0.15


def _count(f):
    import pyarrow.parquet as pq
    t = pq.read_table(f)
    return f, float(sum(np.asarray(c, dtype=np.float64).sum() for c in t.columns))


def main():
    cfg = C.load(None)
    C.setup_paths(cfg)
    import camb
    import nbval_theory as T
    W = Path(C.need(cfg, 'workdir'))
    outs = sorted((W/'out').glob('fid*_*.npz'))
    outs = [o for o in outs if o.stem.endswith('_big') or o.stem.startswith('fidsmall_')]
    jobs, meta = [], {}
    for o in outs:
        z = np.load(o, allow_pickle=True)
        m = json.loads(str(z['meta']))
        zeff, steps = np.array(m['zeff']), np.array(m['steps'])
        sim = Path(m['sim'])
        sel = np.where(zeff < ZMAX)[0]
        files = [str(sim/f'particles_{int(steps[j])}_4096.parquet') for j in sel]
        meta[o.stem] = dict(sim=str(sim), sel=sel.tolist(), files=files,
                            A={s: z[f'{s}__A'].tolist() for s in ('DESY6', 'NGC')},
                            z_near=m['z_near'], z_far=m['z_far'], theory_cosmo=m.get('theory_cosmo'),
                            nbar=m.get('nbar'))
        jobs += files
    print(len(outs), 'runs,', len(jobs), 'files', flush=True)
    with Pool(48) as p:
        counts = dict(p.imap_unordered(_count, jobs, chunksize=4))
    res = {}
    bgc = {}
    for name, m in meta.items():
        c = m['theory_cosmo']
        if c is None:
            nb_cp = (Path(m['sim'])/'control.par').read_text()
            import re
            ng = float(re.search(r'^\s*nGrid\s*=\s*([0-9.eE+]+)', nb_cp, re.M).group(1))
            L = float(re.search(r'^\s*dBoxSize\s*=\s*([0-9.eE+]+)', nb_cp, re.M).group(1))
            m['nbar'] = (ng/L)**3
            c = T.cosmo_from_sim(m['sim'])
        key = json.dumps(c, sort_keys=True)
        if key not in bgc:
            bgc[key] = camb.get_background(T.camb_params(c, kmax=1., zs=[0.]))
        bg = bgc[key]
        e = np.append(m['z_near'], m['z_far'][-1])
        chi = bg.comoving_radial_distance(e)*c['h']
        Nexp = T.expected_particles(m['nbar'], chi)
        Nact = Nexp.copy()
        for j, f in zip(m['sel'], m['files']):
            Nact[j] = counts[f]
        r = dict(count_ratio_lowz=(Nact[m['sel']]/Nexp[m['sel']]).tolist())
        for s, A in m['A'].items():
            A = np.asarray(A)
            r[s] = ((A**2/Nact).sum(1)/(A**2/Nexp).sum(1)).tolist()
        res[name] = r
    od = W/'shot_noise_validation'
    od.mkdir(exist_ok=True)
    (od/'noise_factors.json').write_text(json.dumps(dict(zmax=ZMAX, runs=res), indent=1))
    for grp in ('fid_', 'fidsmall_'):
        F = np.array([v['DESY6'] for k, v in res.items() if k.startswith(grp)])
        print(grp, len(F), 'DESY6 noise factor mean', F.mean(0).round(4), 'sd', F.std(0).round(4))
    print('saved', od/'noise_factors.json')


if __name__ == '__main__':
    main()
