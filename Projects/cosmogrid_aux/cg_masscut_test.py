#!/usr/bin/env python3
"""How much of the production baryonic suppression comes from halos below the CosmoGrid FoF floor?

CosmoGrid FoF catalogues stop at 150 particles (M_FoF >= 1.5-3.9e13 Msun across the grid, ~2.0e13 Msun at the
CosmoGrid fiducial cosmology), whereas production baryonifies all FoF halos with M > 1e13 Msun (Gower St resolves
them with ~150 particles).  On a Gower St Fiducial simulation (production inputs at NERSC: 4096 particle counts,
FoF parquets) baryonify the z < 1 shells with the production code twice, halos M > 10^13.0 and M > 10^CUT, for
several baryon draws, and compare the DES Y6 tomographic convergence C_ell (mean n(z), full sky, noiseless):
  ratio(l) = C_l[cut] / C_l[13.0]   and the fraction of the suppression S = 1 - C_b/C_dmo carried by the missing halos.

usage: cg_masscut_test.py GOWER_SIM OUTDIR [--cuts 13.3 13.6] [--nproc 64]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import healpy as hp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cg_adapter as cga                                                       # noqa: E402
sys.path.insert(0, str(cga.LFM))
sys.path.insert(0, str(cga.LFM/'Projects'/'des_decade_run'))
import make_mocks as mm                                                        # noqa: E402
from LSS_forward_model.cosmology import read_sims_params, recover_shell_info    # noqa: E402
from LSS_forward_model.halos import save_halocatalog, load_halo_catalog          # noqa: E402
from LSS_forward_model.maps import (build_shells, baryonify_density_shells, apply_nz_shifts_and_build_shells,   # noqa
                                    load_or_save_updated_params)
import cg_kappa_validation as kv                                               # noqa: E402

DRAWS = {  # production prior (make_mocks.BARYON_PRIORS): M_c log10 [12.5, 15.5], theta_ej [3, 10], eta log10 [-2, -0.1]
    'central': {'M_c': 10**14.0, 'theta_ej': 6.5, 'eta': 10**-1.05},
    'strong': {'M_c': 10**15.0, 'theta_ej': 8.0, 'eta': 10**-0.5},
    'lowMc': {'M_c': 10**12.5, 'theta_ej': 6.5, 'eta': 10**-1.05},
    'corner': {'M_c': 10**15.5, 'theta_ej': 10.0, 'eta': 10**-0.1},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sim', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--cuts', nargs='+', type=float, default=[13.3, 13.6])
    ap.add_argument('--nproc', type=int, default=32)
    ap.add_argument('--draws', nargs='+', default=list(DRAWS))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t = {}
    sp, cb = read_sims_params(str(args.sim) + '/')
    shells_info = recover_shell_info(str(args.sim/'z_values.txt'), max_z=49)
    shells, steps, _ = build_shells(shells_info)
    cat = args.out/'halo_lightcone_z1_m13.parquet'
    if not cat.exists():
        t0 = time.time()
        save_halocatalog(shells_info, sp, max_redshift=1.0, halo_snapshots_path=str(args.sim), catalog_path=str(cat),
                         log10_mass_limit=13.0, include_ia_shapes=False, nproc=32)
        t['halo_lightcone'] = time.time() - t0
    halos = load_halo_catalog(str(cat), cb['colossus_params'], sp, 13.0, no_calib=True)
    halos = {k: v[halos['z'] < mm.BARYONS['max_z_halo_catalog']] for k, v in halos.items()}
    logM = np.log10(halos['M'])
    dmo = np.load(args.sim/'delta_1024.npy', mmap_mode='r')        # production DMO shells (same downgrade)
    nzd = np.load(kv.NZ, allow_pickle=True).item()
    z, nz = np.asarray(nzd['z_rebinned']), np.asarray(nzd['nz_rebinned'])
    _, _, _, _, ngal = apply_nz_shifts_and_build_shells(z, nz, np.zeros(len(nz)), shells_info)
    ngal = np.asarray(ngal)
    if ngal.shape[0] != len(nz):
        ngal = ngal.T
    bpars = []
    draws = {k: DRAWS[k] for k in args.draws}
    for name, v in draws.items():
        bpars.append(load_or_save_updated_params(str(args.out) + '/', mm.BARYONS['base_params_path'],
                                                 f'bpar_{name}.npy', v, overwrite=True)[0])
    res = {'n_halos': {}, 'timings': t, 'draws': {k: {kk: float(vv) for kk, vv in v.items()} for k, v in draws.items()},
           'sim': str(args.sim)}
    cls = {}

    def kappa_cl(dens):
        kt = kv.kappa_bins(dens, shells, cb['pars_camb'], ngal)
        return np.array([hp.anafast(k, lmax=kv.LMAX, iter=0) for k in kt])

    cls['dmo'] = kappa_cl(dmo)
    for cut in [13.0] + list(args.cuts):
        m = logM > cut
        h = {k: v[m] for k, v in halos.items()}
        res['n_halos'][str(cut)] = int(m.sum())
        t0 = time.time()
        # exactly the production call (make_mocks.py): counts read from the simulation's 4096 parquets
        dens = baryonify_density_shells(str(args.sim) + '/', sp, cb['cosmo_pyccl'], h, bpars, mm.NSIDE, shells_info,
                                        shells, cb['pars_camb'], nproc=args.nproc, seed=12345)
        t[f'baryonify_{cut}'] = time.time() - t0
        for name, d in zip(draws, dens):
            cls[f'{name}_{cut}'] = kappa_cl(d)
        print(cut, m.sum(), 'halos', f'{time.time() - t0:.0f} s', flush=True)
    np.savez(args.out/'masscut_cls.npz', **cls)
    LR = [(100, 300), (300, 1000), (1000, 2000)]
    for name in draws:
        ref = cls[f'{name}_13.0']
        S_ref = 1 - ref/cls['dmo']
        for cut in args.cuts:
            r = cls[f'{name}_{cut}']/ref
            S = 1 - cls[f'{name}_{cut}']/cls['dmo']
            res.setdefault('ratio_cut_over_13', {}).setdefault(name, {})[str(cut)] = {
                f'{lo}-{hi}': [float(r[b, lo:hi + 1].mean()) for b in range(4)] for lo, hi in LR}
            res.setdefault('suppression_fraction_kept', {}).setdefault(name, {})[str(cut)] = {
                f'{lo}-{hi}': [float(S[b, lo:hi + 1].mean()/S_ref[b, lo:hi + 1].mean()) for b in range(4)] for lo, hi in LR}
        res.setdefault('suppression_13', {})[name] = {f'{lo}-{hi}': [float(S_ref[b, lo:hi + 1].mean()) for b in range(4)]
                                                     for lo, hi in LR}
    (args.out/'masscut.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
