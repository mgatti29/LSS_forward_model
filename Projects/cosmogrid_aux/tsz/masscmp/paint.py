#!/usr/bin/env python3
"""Paint one Compton-y map (painter 8185462 chain, FLAMINGO-calibrated FIDUCIAL parameters of
tsz_independent_v1.json, no refit, no random draw) from a halos.npz with a chosen mass column used as M200c.
usage: paint.py HALOS.npz MASSKEY LOG10_MIN SPJSON OUT.npy [--nside 1024] [--njobs 128] [--zmax 1.5]
Selection: z < zmax and MASS >= 10**LOG10_MIN on the painted mass itself."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/pscratch/sd/m/mgatti/CMBLensForge_tsz')
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cg_tsz as T                                                               # noqa: E402
from cmblensforge.tsz import painter as P                                       # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('halos'); ap.add_argument('mass'); ap.add_argument('lmin', type=float); ap.add_argument('sp')
ap.add_argument('out'); ap.add_argument('--nside', type=int, default=1024); ap.add_argument('--njobs', type=int, default=128)
ap.add_argument('--zmax', type=float, default=1.5)
ap.add_argument('--selkey', default=None, help='select on this column instead of the painted mass')
a = ap.parse_args()
out = Path(a.out)
if out.exists():
    print('exists', out); sys.exit(0)
try:                                        # claim (several runners share one list)
    Path(str(out) + '.lock').mkdir(parents=True)
except FileExistsError:
    print('claimed elsewhere', out); sys.exit(0)
cfg = P.load_config(T.core.PAINTER_CONFIG)
theta = [cfg['free_parameters'][k]['fiducial'] for k in P.FREE]
spj = json.loads(Path(a.sp).read_text())
sp = spj.get('sims_parameters', spj)
cosmo_ccl, cdict, _ = T.cosmology(sp)
H = np.load(a.halos)
M = H[a.mass]
S = M if a.selkey is None else H[a.selkey]
s = (H['z'] < a.zmax) & (S >= 10**a.lmin)
t = time.time()
y = P.paint(H['ra'][s], H['dec'][s], H['z'][s], M[s], P.build_params(theta, cfg), cosmo_ccl, cdict, nside=a.nside,
            z_max=a.zmax, njobs=a.njobs)
out.parent.mkdir(parents=True, exist_ok=True)
np.save(str(out) + '.tmp.npy', y.astype(np.float32))
Path(str(out) + '.tmp.npy').rename(out)
Path(str(out)[:-4] + '.json').write_text(json.dumps(dict(halos=a.halos, mass=a.mass, selkey=a.selkey, lmin=a.lmin, zmax=a.zmax, n=int(s.sum()),
    theta=dict(zip(P.FREE, theta)), nside=a.nside, njobs=a.njobs, mean=float(y.mean()), t=time.time() - t)))
print(out.name, 'n', int(s.sum()), 'mean %.3e' % y.mean(), 't %.0f' % (time.time() - t), flush=True)
