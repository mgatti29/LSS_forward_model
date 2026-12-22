#!/usr/bin/env python3
"""Production FoF->M200c shift (h-fixed package relation, Omega_m0 at all z) vs the abundance-matched theory shift
(W13 FoF b=0.2 -> T08 200c, same cumulative density) per cosmology; and the production relation with Omega_m(z).
usage: shift_theory.py OUTROOT"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent.parent))
import cg_tsz as T
import analyze as A
O = Path(sys.argv[1])
from LSS_forward_model.halos import infer_overdensity_from_fof, fof_to_mdelta
from colossus.cosmology import cosmology as cc
import pyccl as ccl
C = {'FLAMINGO': json.loads((O/'ref'/'sp_flamingo.json').read_text())}
for c in ('066206', '047676', '120802', '093810', '025075'):
    p = O/'cg'/f'cosmo_{c}_r0'/'info.json'
    if p.exists():
        C[c] = json.loads(p.read_text())['sims_parameters']
    else:
        import cg_adapter as cga
        C[c] = cga.sims_parameters_from_row(cga.metainfo_row(f'/global/cfs/cdirs/des/cosmogrid/raw/grid/cosmo_{c}/run_0'))[0]
LM = np.array([13.75, 14.25, 14.75]); ZZ = [0.3, 0.75, 1.25]
res = {}
for name, sp in C.items():
    _, _, colp = T.cosmology(sp)
    cc.addCosmology('x' + name, colp); cc.setCosmology('x' + name, persistence='')
    cos = A.ccl_cosmo(sp)
    r = {'Om': sp['Omega_m'], 's8': sp['sigma_8']}
    for z in ZZ:
        omz = float(ccl.omega_x(cos, 1/(1 + z), 'matter'))
        prod, prodz = [], []
        for m in LM:
            D, c = infer_overdensity_from_fof(10**m, 10**m*sp['h'], z=z, conc_corr_factor=True, cosmo=cc)
            prod.append(np.log10(fof_to_mdelta(10**m, D, c, 200, 'crit', Omega_m=sp['Omega_m'], H0=sp['h']*100)/10**m))
            prodz.append(np.log10(fof_to_mdelta(10**m, D, c, 200, 'crit', Omega_m=omz, H0=sp['h']*100)/10**m))
        am = A.implied_theory_shift(sp, z, LM)
        r[z] = dict(prod=prod, prod_omz=prodz, am_W13_T08=am.tolist())
        print(f"{name:9s} Om {sp['Omega_m']:.3f} s8 {sp['sigma_8']:.3f} z {z}: prod " + ' '.join(f'{x:+.3f}' for x in prod)
              + ' | AM(T08<-W13) ' + ' '.join(f'{x:+.3f}' for x in am) + ' | prod-AM ' + ' '.join(f'{a-b:+.3f}' for a, b in zip(prod, am)), flush=True)
    res[name] = r
(O/'shift_theory.json').write_text(json.dumps(res, default=float, indent=1))
