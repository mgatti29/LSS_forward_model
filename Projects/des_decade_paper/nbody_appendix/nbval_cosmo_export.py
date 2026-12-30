#!/usr/bin/env python3
"""Write out/<name>.cosmo.json (theory cosmology + particle density) for Gower outputs measured before the
cosmology was embedded in the meta (branch commit e5ee429).  Run at the site that holds the simulations:
    NBVAL_SITE=hypatia python nbval_cosmo_export.py [--config ...]
then ship the *.cosmo.json files with the *.npz.  nbval_compare.py uses them when the run directory is not readable.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nbval_config as C       # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=None)
    a = ap.parse_args()
    cfg = C.load(a.config)
    C.setup_paths(cfg)
    import nbval_theory as T
    from nbval_measure import gower_nbar_local
    od = Path(C.need(cfg, 'workdir'))/'out'
    n = 0
    for p in sorted(od.glob('*.npz')):
        if p.name.endswith('.tmp.npz'):
            continue
        meta = json.loads(str(np.load(p, allow_pickle=False)['meta']))
        if meta.get('kind') != 'gower' or 'theory_cosmo' in meta:
            continue
        sc = p.with_suffix('.cosmo.json')
        sc.write_text(json.dumps(dict(sim=meta['sim'], theory_cosmo=T.cosmo_from_sim(meta['sim']),
                                      nbar=gower_nbar_local(meta['sim'])), indent=1))
        n += 1
    print(f'{n} sidecars written in {od}')


if __name__ == '__main__':
    main()
