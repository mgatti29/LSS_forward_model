#!/usr/bin/env python3
"""Mass-definition comparison (2026-12-22), reference side (FLAMINGO cosmology, read-only inputs):
  flamingo : FLAMINGO L1_m9 DMO lightcone FoF halos of the painter validation (/pscratch/sd/m/mgatti/bcm_tsz/halos.npz,
             M = FoF physical Msun, z < 1.5) + FoF -> M200c with the production interpolator (cg_tsz) at the FLAMINGO
             cosmology (read_sims_params(GowerSt2/Flamingo_Big_SO), as the validation); SOAP native M200c of the FoF hosts
             (flamingo_reduced/L1000N1800_DMO_FIDUCIAL_SOAP_FOF_halo_cat_marco_2.fits, M200c > 1e13, z < 1.5).
  bigso    : PKDGRAV twin Flamingo_Big_SO lightcone (tsz_massdef_study/big/lightcone.npz: logfof, logso = native SO
             M200c, physical Msun), z < 1.5, + production conversion.
Writes OUTROOT/ref/{flamingo,flamingo_soap,bigso}/halos.npz and OUTROOT/ref/sp_flamingo.json."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, '/global/u2/m/mgatti/LSS_forward_model')
import cg_tsz as T                                                               # noqa: E402

out = Path(sys.argv[1])/'ref'
for d in ('flamingo', 'flamingo_soap', 'bigso'):
    (out/d).mkdir(parents=True, exist_ok=True)
from LSS_forward_model import cosmology as lcos                                  # noqa: E402
sp, _ = lcos.read_sims_params('/global/cfs/cdirs/m5099/GowerSt2/Flamingo_Big_SO')
sp = {k: (float(v) if np.ndim(v) == 0 and isinstance(v, (int, float, np.floating)) else v) for k, v in sp.items()}
(out/'sp_flamingo.json').write_text(json.dumps(sp, indent=1, default=float))
_, _, colp = T.cosmology(sp)
f = T.fof_to_m200c_interpolator(sp, colp, nproc=64)
d = dict(np.load('/pscratch/sd/m/mgatti/bcm_tsz/halos.npz'))
conv = f(np.column_stack([np.log10(d['M']), d['z']]))
dl = np.log10(conv/d['M200c'])
print('flamingo: recomputed vs validation-stored M200c dlog: median %.2e max|.| %.2e' % (np.median(dl), np.abs(dl).max()))
np.savez(out/'flamingo'/'halos.npz', ra=d['ra'], dec=d['dec'], z=d['z'], M=d['M'], M200c_conv=conv)
from astropy.io import fits                                                     # noqa: E402
h = fits.open('/global/cfs/cdirs/des/ajzhou/shear_sbi/flamingo_reduced/L1000N1800_DMO_FIDUCIAL_SOAP_FOF_halo_cat_marco_2.fits',
              memmap=True)[1].data
z = np.asarray(h['z'], np.float64); s = z < 1.5
np.savez(out/'flamingo_soap'/'halos.npz', ra=np.asarray(h['ra'], np.float64)[s], dec=np.asarray(h['dec'], np.float64)[s],
         z=z[s], M200c_so=np.asarray(h['M'], np.float64)[s])
b = np.load('/pscratch/sd/m/mgatti/tsz_massdef_study/big/lightcone.npz')
s = b['z'] < 1.5
z = b['z'][s].astype(np.float64)
M = 10.0**b['logfof'][s].astype(np.float64)
np.savez(out/'bigso'/'halos.npz', ra=b['ra'][s], dec=b['dec'][s], z=z, M=M, M200c_so=10.0**b['logso'][s].astype(np.float64),
         M200c_conv=f(np.column_stack([np.log10(M), z])))
print('done', flush=True)
