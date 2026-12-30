#!/usr/bin/env python3
"""Measured Poisson shot-noise spectra of Gower St Fiducial run 1 (big and small) from the existing per-shell Poisson
realisations `<sim>/<step>_SN_4096.npy` (dict: 'sn' = Poisson(mean_N)/mean_N - 1 at NSIDE 4096, mean_N = mean particle
count per pixel of that shell; Projects: CMB_lensing_SBI/high_res_desy6/Flagship.ipynb, Flamingo_lightcone.ipynb).

Each noise shell goes through EXACTLY the signal chain of nbval_measure (production downgrade: map2alm(lmax 2048)
/ pixwin(4096), alm2map(1024, pixwin=True); same shell windows, restrict partition, GLASS Born planes, same frozen n(z))
and the kappa auto spectra are written as an nbval output (kind gower, cl_cb = noise spectrum, no neutrino term:
the particles are cb, the noise source weight is the same Omega_m kernel as the signal).  The analytic model of
nbval_compare.shot_noise is then compared with it (sn_compare.py).

usage: sn_measure.py --sim /global/cfs/cdirs/m5099/GowerSt2/Fiducial/1_big --out out_sn/sn_fid_1_big.npz
"""
import argparse
import sys
import time
from pathlib import Path

import healpy as hp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nbval_measure as M   # noqa: E402

_F = {}


def _down_sn(i):
    d = np.load(_F['files'][i], allow_pickle=True).item()
    sn = np.asarray(d['sn'], np.float64)
    st = dict(file=_F['files'][i], mean=float(sn.mean()), var=float(sn.var()), npix=int(sn.size))
    nin = hp.npix2nside(sn.size)
    alm = hp.map2alm(sn, lmax=M.LMAX)
    alm = hp.almxfl(alm, 1.0/hp.sphtfunc.pixwin(nin)[:M.LMAX + 1])
    return i, hp.alm2map(alm, nside=M.NSIDE, pixwin=True).astype(np.float32), st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sim', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--samples', nargs='+', default=['DESY6', 'NGC'])
    ap.add_argument('--nproc', type=int, default=12)
    ap.add_argument('--config', default=None)
    a = ap.parse_args()
    M.init(a.config)
    from LSS_forward_model.maps import fork_pool
    sim = Path(a.sim)
    # shell geometry, cosmology, kernels exactly as the signal measurement (density replaced below)
    orig = M.GOWER_DENSITY
    S = None
    try:
        S = M.setup_gower(sim, a.nproc) if (sim/orig[0]).exists() else None
    except SystemExit:
        S = None
    if S is None:
        raise SystemExit('signal setup failed')
    files = [str(sim/f'{int(s)}_SN_4096.npy') for s in S['steps']]
    miss = [f for f in files if not Path(f).exists()]
    if miss:
        raise SystemExit(f'missing SN shells: {miss[:5]} ... ({len(miss)})')
    t0 = time.time()
    _F['files'] = files
    out = np.empty((len(files), hp.nside2npix(M.NSIDE)), np.float32)
    stats = [None]*len(files)
    pool = fork_pool(min(a.nproc, len(files)))
    try:
        for i, m, st in pool.imap_unordered(_down_sn, range(len(files))):
            out[i], stats[i] = m, st
    finally:
        pool.terminate()
    M.log(f'SN shells downgraded ({time.time() - t0:.0f} s)')
    S['density'] = out
    S['nu_mode'] = 'none'
    S['density_source'] = dict(kind='poisson_sn', files=[Path(f).name for f in files[:2]] + ['...'],
                               sn_var=[s['var'] for s in stats], sn_npix=stats[0]['npix'])
    res = M.measure(S, a.samples, a.nproc)
    res['meta']['shot_noise_measurement'] = True
    M.save(res, a.out)
    M.log('saved', a.out)


if __name__ == '__main__':
    main()
