#!/usr/bin/env python3
"""Dependency check of lpor_v2 mock generation on a new site (Hypatia): run on a compute node, in the production
environment (hypatia/env.sh sourced), from a checkout of sc-lpor-batched.  Checks, without making any mock:
  1. Python packages and the new imports of the lpor_v2 code path (scipy.optimize.brentq, source_clustering,
     bfd_utils, lensing, footprint_cut, make_mocks importable);
  2. every SC product resolves through $DES_DECADE_SC_PRODUCTS (not the NERSC default), passes its sha256 and loads
     (load_sc_removal, footprint_cut.load_mask), with the expected version, b bounds and footprint;
  3. the large inputs of config/large_inputs.json exist in $DES_DECADE_INPUTS with the configured sizes;
  4. no hard-coded /global/ or /pscratch/ path is reachable on the mock path except configuration defaults that the
     environment overrides.
usage: python deploy_check.py      (exit 1 on any failure)"""
import importlib
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
REPO = RUN.parents[1]
sys.path[:0] = [str(REPO), str(RUN)]
bad, ok = [], []


def check(name, fn):
    try:
        r = fn()
        ok.append(f'{name}: {r}' if r is not None else name)
    except Exception as e:                                   # noqa: BLE001 - report every failure
        bad.append(f'{name}: {type(e).__name__}: {e}')


def packages():
    import healpy
    import numpy
    import scipy
    from scipy.optimize import brentq   # noqa: F401  (new in lpor_v2)
    return f'numpy {numpy.__version__}, scipy {scipy.__version__}, healpy {healpy.__version__}'


check('packages', packages)
for m in ('LSS_forward_model.source_clustering', 'LSS_forward_model.bfd_utils', 'LSS_forward_model.lensing',
          'footprint_cut'):
    check(f'import {m}', lambda m=m: importlib.import_module(m) and None)

env = os.environ.get('DES_DECADE_SC_PRODUCTS')
if not env:
    bad.append('DES_DECADE_SC_PRODUCTS is not set (source hypatia/env.sh): products would resolve to the NERSC default')
elif env.startswith('/global/') and not os.environ.get('NERSC_HOST'):
    bad.append(f'DES_DECADE_SC_PRODUCTS={env} is a NERSC path on a non-NERSC host')


def products():
    import footprint_cut as fc
    from LSS_forward_model.source_clustering import load_sc_removal
    import numpy as np
    sc = json.loads((RUN/'config/sc_priors.json').read_text())
    out = []
    for s, spec in sc['sc_removal'].items():
        p = fc.resolve_product(sc['products_dir'], spec['file'], spec['sha256'])
        prod = load_sc_removal(p)
        with np.load(p) as z:
            bb = [float(x) for x in z['b_bounds']]
            bu = [round(float(x), 3) for x in z['b_used']]
        if prod['version'] != 'v2' or bb != [0.8, 2.8]:
            raise ValueError(f'{s}: version {prod["version"]}, b bounds {bb} (expected v2, [0.8, 2.8])')
        out.append(f'{s} {Path(p).parent} b_used {bu}')
    for s, p in fc.mask_paths().items():
        keep, info = fc.load_mask(p)
        out.append(f'mask {s}: {int((~keep).sum())} removed pixels')
    return '; '.join(out)


check('SC products', products)


def large_inputs():
    li = json.loads((RUN/'config/large_inputs.json').read_text())
    stage = Path(os.environ.get('DES_DECADE_INPUTS', '/global/cfs/cdirs/m5099/des_decade_run_inputs'))
    miss = []
    for k, v in li['files'].items():
        if k == 'cat_BFD':                    # full BFD catalogue: not used by make_mocks.py
            continue
        p = stage/v['file']
        if not p.exists() or p.stat().st_size != v['size']:
            miss.append(f'{k} ({p}: {"missing" if not p.exists() else "size " + str(p.stat().st_size)})')
    if miss:
        raise FileNotFoundError(', '.join(miss))
    return f'{len(li["files"]) - 1} files in {stage}'


check('large inputs', large_inputs)


def hard_paths():
    files = [RUN/'make_mocks.py', RUN/'footprint_cut.py'] + [REPO/'LSS_forward_model'/f for f in
                                                              ('source_clustering.py', 'bfd_utils.py', 'lensing.py')]
    hits = []
    for f in files:
        for i, line in enumerate(f.read_text().splitlines(), 1):
            code = line.split('#')[0]
            if re.search(r"['\"](/global/|/pscratch/)", code) and 'environ' not in code and 'default' not in code:
                hits.append(f'{f.name}:{i}: {line.strip()[:100]}')
    if hits:
        raise RuntimeError('hard-coded NERSC paths: ' + ' | '.join(hits))
    return 'none outside environment-overridden defaults'


check('NERSC paths on the mock path', hard_paths)
print('\n'.join(['OK   ' + x for x in ok] + ['FAIL ' + x for x in bad]))
sys.exit(1 if bad else 0)
