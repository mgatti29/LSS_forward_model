#!/usr/bin/env python3
"""Like-for-like FoF->M200c shifts at log M_FoF 13.85 / 14.10 / 14.35, cumulative counts over each z bin's volume:
empirical N-body (FLAMINGO SOAP vs FoF, Big_SO so vs fof; from hmf.json), production conversion on the catalogues
(conv vs fof), and theory abundance matching W13 -> T08 and W13 -> D16 integrated over the same z bin.
usage: am_matched.py OUTROOT"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import analyze as A
import hm_model as HMM
import pyccl as ccl
O = Path(sys.argv[1]); H = json.loads((O/'hmf.json').read_text())
AT = np.array([13.85, 14.10, 14.35])
ZB = [(0.1, 0.5), (0.5, 1.0), (1.0, 1.5)]
M = HMM.mfs()
def theory(sp, X, zlo, zhi):
    cosmo = A.ccl_cosmo(sp); lg = np.arange(12.5, 16.5, 0.01); zs = np.linspace(zlo, zhi, 15)
    dV = np.array([ccl.comoving_radial_distance(cosmo, 1/(1+z))**2/ccl.h_over_h0(cosmo, 1/(1+z)) for z in zs])
    cw = np.trapz(dV[:, None]*np.array([HMM.cum(M['W13'], cosmo, lg, 1/(1+z)) for z in zs]), zs, axis=0)
    cx = np.trapz(dV[:, None]*np.array([HMM.cum(M[X], cosmo, lg, 1/(1+z)) for z in zs]), zs, axis=0)
    return np.interp(-np.interp(AT, lg, cw), -cx, lg) - AT
def emp(cf, cs, thr):
    return np.interp(-np.interp(AT, thr, cf), -np.asarray(cs, float), thr) - AT
spF = json.loads((O/'ref'/'sp_flamingo.json').read_text())
L, out = [f'shift log10(M200c/M_FoF) at log M_FoF {AT.tolist()}, cumulative over the z bin'], {}
for zlo, zhi in ZB:
    zk = f'{zlo}-{zhi}'; L.append(f'z {zk}')
    thr = np.array(H['F']['cum'][zk]['thr'])
    rows = {'FLAMINGO N-body SOAP vs FoF': emp(H['F']['cum'][zk]['fof'], H['F_soap']['cum'][zk]['so'], thr),
            'Big_SO N-body so vs fof': emp(H['B']['cum'][zk]['fof'], H['B']['cum'][zk]['so'], thr),
            'FLAMINGO production conv': emp(H['F']['cum'][zk]['fof'], H['F']['cum'][zk]['conv'], thr),
            'FLAMINGO theory W13->T08': theory(spF, 'T08', zlo, zhi), 'FLAMINGO theory W13->D16': theory(spF, 'D16', zlo, zhi)}
    for c in ('066206', '047676', '120802'):
        n = f'CG_cosmo_{c}_r0'; sp = json.loads((O/'cg'/f'cosmo_{c}_r0'/'info.json').read_text())['sims_parameters']
        e = emp(H[n]['cum'][zk]['fof'], H[n]['cum'][zk]['conv'], thr)
        e[np.interp(AT, thr, H[n]['cum'][zk]['fof']) > H[n]['cum'][zk]['conv'][0]] = np.nan    # conv threshold below 13.7
        rows[f'{c} (Om {sp["Omega_m"]:.2f}) production conv'] = e
        rows[f'{c} theory W13->T08'] = theory(sp, 'T08', zlo, zhi); rows[f'{c} theory W13->D16'] = theory(sp, 'D16', zlo, zhi)
    for k, v in rows.items():
        L.append(f'   {k:36s} ' + ' '.join(f'{x:+.3f}' for x in v))
    out[zk] = {k: v.tolist() for k, v in rows.items()}
(O/'am_matched.json').write_text(json.dumps(out, indent=1)); (O/'am_matched.txt').write_text('\n'.join(L) + '\n'); print('\n'.join(L))
