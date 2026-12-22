#!/usr/bin/env python3
"""Halo-model cosmology factors C(cosmo)/C(FLAMINGO) for yy and y x kappa_CMB at M200c >= 10^13.7, z < 1.5
(hm_completeness.one: Tinker08 200c, Arnaud GNFW, CAMB linear; used ONLY to remove the cosmology difference between a
CosmoGrid run and FLAMINGO, not as a pressure model).  usage: hm_factor.py OUTROOT"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import hm_completeness as hm
O = Path(sys.argv[1])
hm.MCUTS = {'m200c13p7': 13.7 - hm.DLOG_FOF}
hm.ZMAX = [1.5]
BANDS = [(100, 300), (300, 600), (600, 1000), (1000, 1500), (1500, 2000)]
spF = json.loads((O/'ref'/'sp_flamingo.json').read_text())
def row(sp):
    return dict(H0=sp['h']*100, Om=sp['Omega_m'], O_cdm=sp['Omega_cdm'], Ob=sp['Omega_b'], s8=sp['sigma_8'], ns=sp['n_s'],
                w0=sp['w0'], m_nu=sp['m_nu']/3, box_size_Mpc_over_h=900., n_particles=832**3, path_sim=b'x')
ref = hm.one(row(spF))
out = {}
for c in ('066206', '047676', '120802'):
    sp = json.loads((O/'cg'/f'cosmo_{c}_r0'/'info.json').read_text())['sims_parameters']
    r = hm.one(row(sp))
    out[c] = {st: [hm.band(r['cl']['m200c13p7_z1.5'][st], a, b)/hm.band(ref['cl']['m200c13p7_z1.5'][st], a, b) for a, b in BANDS]
              for st in ('yy', 'yk')}
    print(c, {k: np.round(v, 3).tolist() for k, v in out[c].items()}, flush=True)
(O/'hm_factor.json').write_text(json.dumps(out, indent=1))
