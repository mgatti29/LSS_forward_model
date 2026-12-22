#!/usr/bin/env python3
"""Catalogue-level tSZ moments with the painter's own Y(M200c, z) (ym_<cosmo>.npz): S1 = sum Y (∝ <y>, 2-halo
amplitude), S2 = sum Y^2 (∝ one-halo C_yy at low l), for painted mass >= 10^13.7, z in [0.1, 1.5), per sample and mass
definition, divided by the same moments of Tinker08 200c in the sample's own cosmology.  Because Y(M,z) is the painter's
(incl. f_b = Omega_b/Omega_m), this ratio isolates the abundance of halos in the painted mass definition.
Also writes expected cosmology factors E1, E2 (T08 x Y) relative to FLAMINGO.  usage: ymom.py OUTROOT"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import analyze as A
import pyccl as ccl
O = Path(sys.argv[1])
ZL, ZH, LMIN = 0.1, 1.5, 13.7
t08 = ccl.halos.MassFuncTinker08(mass_def=ccl.halos.MassDef200c)
out, th = {}, {}
zs = np.linspace(ZL, ZH, 57); lg = np.linspace(LMIN, 15.8, 85)
for name, hp_, sp, mdefs in A.samples():
    Yf = A.ygrid(name)
    cos = 'flamingo' if name[0] in 'FB' else name.split('_')[2]
    if cos not in th:
        c = A.ccl_cosmo(sp)
        dV = np.array([4*np.pi*ccl.comoving_radial_distance(c, 1/(1+z))**2*ccl.physical_constants.CLIGHT_HMPC/c['h']
                       / ccl.h_over_h0(c, 1/(1+z)) for z in zs])
        n = np.array([t08(c, 10**lg, 1/(1+z)) for z in zs])            # dn/dlog10M [Mpc^-3]
        LG, ZZ = np.meshgrid(lg, zs)
        Y = Yf(LG.ravel(), ZZ.ravel()).reshape(LG.shape)
        th[cos] = (np.trapz(dV*np.trapz(n*Y, lg, axis=1), zs), np.trapz(dV*np.trapz(n*Y**2, lg, axis=1), zs))
    H = np.load(hp_)
    z = H['z']
    for md, key in mdefs.items():
        lm = np.log10(H[key])
        s = (z >= ZL) & (z < ZH) & (lm >= LMIN)
        Y = Yf(lm[s], z[s])
        out[f'{name}|{md}'] = dict(S1_over_T08=float(Y.sum()/th[cos][0]), S2_over_T08=float((Y**2).sum()/th[cos][1]))
        print(f'{name:20s} {md:4s} sumY/T08 {out[f"{name}|{md}"]["S1_over_T08"]:.3f}  sumY2/T08 {out[f"{name}|{md}"]["S2_over_T08"]:.3f}', flush=True)
E = {c: dict(E1=th[c][0]/th['flamingo'][0], E2=th[c][1]/th['flamingo'][1]) for c in th}
print('expected T08 x Y moments relative to FLAMINGO:', {c: {k: round(v, 3) for k, v in e.items()} for c, e in E.items()})
(O/'ymom.json').write_text(json.dumps(dict(samples=out, expected_vs_flamingo=E), indent=1))
