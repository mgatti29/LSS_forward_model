#!/usr/bin/env python3
"""Fiducial n(z) of the appendix samples: one frozen npz shared by every site.

  export (NERSC, once):  python nbval_nz.py export OUT.npz
      writes z_<sample>, nz_<sample> (4 x nz) and provenance from Projects/des_decade_paper/sample_table.fiducial_nz
      (DESY6: mean of the 20k paired n(z) realisations; NGC: config/samples.json nz_mean) and prints its sha256.
  load (every stage):    nbval_nz.load(cfg, samples) -> {sample: (z, nz[4])}, checking cfg['nz_sha256'].
The n(z) themselves are collaboration data and are not part of the repository: copy the exported file.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load(cfg, samples):
    from nbval_config import need
    path = Path(need(cfg, 'nz_file'))
    want = cfg.get('nz_sha256')
    got = sha256(path)
    if want and got != want:
        raise SystemExit(f'n(z) file {path}: sha256 {got} != configured {want}')
    d = np.load(path, allow_pickle=False)
    out = {}
    for s in samples:
        if f'nz_{s}' not in d.files:
            raise SystemExit(f'n(z) file {path} has no sample {s}')
        out[s] = (np.asarray(d[f'z_{s}'], float), np.asarray(d[f'nz_{s}'], float))
    return out, dict(nz_file=str(path), nz_sha256=got)


def export(out, samples=('DESY6', 'NGC', 'BFD', 'SGC')):
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent))
    import sample_table as st
    fz = st.fiducial_nz()
    arrays, prov = {}, {}
    for s in samples:
        z, nz, kind, p = fz[s]
        arrays[f'z_{s}'] = np.asarray(z, float)
        arrays[f'nz_{s}'] = np.asarray(nz, float)
        prov[s] = dict(p, kind=kind)
    arrays['provenance'] = json.dumps(prov)
    np.savez(out, **arrays)
    print(out, sha256(out))


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'export':
        export(sys.argv[2])
    else:
        raise SystemExit(__doc__)
