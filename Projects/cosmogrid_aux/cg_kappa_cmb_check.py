#!/usr/bin/env python3
"""Sanity check of a CosmoGrid noiseless kappa_CMB map (cg_make_mocks --kappa-cmb, production make_kappa_cmb):
C_l of kappa_cmb_2048_{dmo,b0}.npy against the pyccl Limber CMB-lensing spectrum (CAMB linear + halofit non-linear,
source z = 1100) of the run's cosmology, binned ratios; and the baryon ratio b0/dmo.
usage: cg_kappa_cmb_check.py RUN_OUT_DIR   (writes kappa_cmb_check.json next to the maps)
"""
import json
import sys
from pathlib import Path

import healpy as hp
import numpy as np
import pyccl as ccl


def main():
    out = Path(sys.argv[1])
    meta = json.loads((out/'cosmogrid_meta.json').read_text())
    sp = meta['sims_parameters']
    c = ccl.Cosmology(Omega_c=sp['Omega_cdm'], Omega_b=sp['Omega_b'], h=sp['h'], A_s=sp['As'], n_s=sp['n_s'],
                      w0=sp['w0'], m_nu=sp['m_nu'], transfer_function='boltzmann_camb',
                      matter_power_spectrum='halofit')
    lmax = 3000
    ell = np.arange(lmax + 1)
    th = np.zeros(lmax + 1)
    th[2:] = ccl.angular_cl(c, ccl.CMBLensingTracer(c, z_source=1100.), ccl.CMBLensingTracer(c, z_source=1100.),
                            ell[2:])
    pw = hp.pixwin(2048, lmax=lmax)
    res = {}
    cls = {}
    for k in ('dmo', 'b0'):
        m = np.load(out/f'kappa_cmb_2048_{k}.npy')
        cls[k] = hp.anafast(m, lmax=lmax, iter=0)
        r = cls[k][2:]/(th[2:]*pw[2:]**2)
        res[k] = {f'{lo}-{hi}': float(r[lo - 2:hi - 1].mean()) for lo, hi in ((8, 30), (30, 100), (100, 300),
                                                                             (300, 1000), (1000, 2000), (2000, 3000))}
    rb = cls['b0']/np.where(cls['dmo'] > 0, cls['dmo'], 1)
    res['b0_over_dmo'] = {f'{lo}-{hi}': float(rb[lo:hi + 1].mean()) for lo, hi in ((100, 300), (300, 1000),
                                                                                  (1000, 2000), (2000, 3000))}
    res['note'] = ('ratio to pyccl halofit Limber x pixwin^2; cosmic variance of one full-sky map: '
                   '~sqrt(2/((2l+1) dl)) per bin')
    (out/'kappa_cmb_check.json').write_text(json.dumps(res, indent=1) + '\n')
    np.savez(out/'kappa_cmb_cls.npz', **cls, theory=th)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
