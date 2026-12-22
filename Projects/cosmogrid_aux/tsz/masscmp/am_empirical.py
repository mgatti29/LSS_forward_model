#!/usr/bin/env python3
"""Abundance-matched shift log10 M200c - log10 M_FoF at equal cumulative counts in z bins, from hmf.json 'cum':
native N-body (FLAMINGO SOAP vs FLAMINGO FoF; Big_SO so vs fof) and the production conversion (conv vs fof).
usage: am_empirical.py OUTROOT"""
import json, sys
from pathlib import Path
import numpy as np
O = Path(sys.argv[1]); H = json.loads((O/'hmf.json').read_text())
def shift(cf, cs, thr, at):
    # thr ascending, counts descending; M_FoF threshold 'at' -> N -> SO threshold with same N
    n = np.interp(at, thr, cf)
    return np.interp(-n, -np.asarray(cs, float), thr) - at
out = {}
for zk in ('0.1-0.5', '0.5-1.0', '1.0-1.5'):
    at = np.array([13.85, 14.1, 14.35])
    thr = np.array(H['F']['cum'][zk]['thr'])
    r = {'FLAMINGO SOAP vs FoF': shift(H['F']['cum'][zk]['fof'], H['F_soap']['cum'][zk]['so'], thr, at),
         'FLAMINGO conv vs FoF': shift(H['F']['cum'][zk]['fof'], H['F']['cum'][zk]['conv'], thr, at),
         'Big_SO so vs fof': shift(H['B']['cum'][zk]['fof'], H['B']['cum'][zk]['so'], thr, at),
         'Big_SO conv vs fof': shift(H['B']['cum'][zk]['fof'], H['B']['cum'][zk]['conv'], thr, at)}
    for n in H:
        if n.startswith('CG_') and n.endswith('_r0'):
            r[f'{n[3:15]} conv vs fof (Om {H[n]["Om"]:.2f})'] = shift(H[n]['cum'][zk]['fof'], H[n]['cum'][zk]['conv'], thr, at)
    print(f'z {zk}, at log M_FoF {at.tolist()}')
    for k, v in r.items():
        print(f'   {k:38s} ' + ' '.join(f'{x:+.3f}' for x in v))
    out[zk] = {k: v.tolist() for k, v in r.items()}
(O/'am_empirical.json').write_text(json.dumps(out, indent=1))
