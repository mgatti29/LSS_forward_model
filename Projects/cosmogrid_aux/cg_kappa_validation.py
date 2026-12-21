#!/usr/bin/env python3
"""Noiseless full-sky tomographic convergence from CosmoGrid or Gower St shells, with the production density and
lensing code, for the numerical-compatibility checks:

  * C_ell of kappa per DES Y6 bin (mean n(z) of Projects/des_decade_run/data/nz_DESY6.npy, glass multi-plane Born
    convergence on NSIDE-1024 shells, exactly the mock lensing chain), and its ratio to Limber theory (package
    theory.LimberTheory, CAMB HMcode/Mead2020, same cosmology) x pixwin(1024)^2;
  * higher-order statistics of the smoothed convergence (Gaussian FWHM 5, 10, 20 arcmin, l <= 2048): variance,
    skewness S3 = <k^3>/<k^2>^2, kurtosis S4 = (<k^4> - 3<k^2>^2)/<k^2>^3, peak counts (local maxima) above
    nu = 0, 1, 2, 3, 4 sigma, full sky;
  * particle shot-noise floor of the shells propagated to kappa (sum_i W_ti^2 / nbar_i, nbar_i = mean counts per
    steradian of shell i), as a fraction of the measured C_ell.

usage: cg_kappa_validation.py --kind cosmogrid RUN [...] --out DIR [--nproc 64]
       cg_kappa_validation.py --kind gower SIM_DIR [...] --out DIR
Output: DIR/<label>.npz
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import healpy as hp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cg_adapter as cga                                                       # noqa: E402
sys.path.insert(0, str(cga.LFM))
import glass                                                                    # noqa: E402
from cosmology import Cosmology                                                  # noqa: E402  (as maps.py)
from LSS_forward_model.cosmology import make_cosmo_bundle, read_sims_params, recover_shell_info   # noqa: E402
from LSS_forward_model.maps import apply_nz_shifts_and_build_shells, build_shells  # noqa: E402

NSIDE = 1024
LMAX = 2 * NSIDE
FWHM = (5.0, 10.0, 20.0)
NUS = (0.0, 1.0, 2.0, 3.0, 4.0)
NZ = cga.LFM/'Projects'/'des_decade_run'/'data'/'nz_DESY6.npy'


def theory_cls(sp, cosmo_bundle, z, nz):
    from LSS_forward_model.theory import LimberTheory
    import copy
    pars = copy.deepcopy(cosmo_bundle['pars_camb'])
    th = LimberTheory(pars, lmax=LMAX, nonlinear='mead')
    th.set_Wshear(np.column_stack([z, nz.T]))
    cl = th.cl_gg(nonlinear=True, lmax=LMAX)
    return np.array([cl[i, i] for i in range(nz.shape[0])])


def hos(kmap, lmax=LMAX):
    alm = hp.map2alm(kmap, lmax=lmax, use_pixel_weights=False, iter=0)
    neigh = hp.get_all_neighbours(NSIDE, np.arange(hp.nside2npix(NSIDE)))
    out = {}
    for f in FWHM:
        m = hp.alm2map(hp.almxfl(alm, hp.gauss_beam(np.radians(f/60), lmax=lmax)), NSIDE)
        m = m - m.mean()
        k2, k3, k4 = np.mean(m**2), np.mean(m**3), np.mean(m**4)
        sig = np.sqrt(k2)
        nb = m[neigh]
        peak = np.all(m[None, :] > nb, axis=0)
        h = m[peak]/sig
        out[f] = dict(var=k2, S3=k3/k2**2, S4=(k4 - 3*k2**2)/k2**3,
                      peaks=np.array([np.sum(h > nu) for nu in NUS], dtype=float))
    return out


def kappa_bins(density, shells, pars_camb, ngal):
    """Born multi-plane convergence of each tomographic bin: sum_i ngal[t, i] kappa_i (glass, as the mocks)."""
    conv = glass.lensing.MultiPlaneConvergence(Cosmology.from_camb(pars_camb))
    kt = np.zeros((ngal.shape[0], hp.nside2npix(NSIDE)))
    for i in range(len(density)):
        conv.add_window(np.asarray(density[i], dtype=np.float64), shells[i])
        kt += ngal[:, i][:, None]*conv.kappa[None, :]
    return kt


def shot_noise(nbar_sr, shells, pars_camb, ngal, delta_shells=None):
    """Kappa shot-noise C_ell (white) of the Born sum: each shell's Poisson noise delta_i with variance 1/nbar_i per
    sr enters kappa_t linearly with the Born weight of the shell; computed by propagating unit white maps is costly,
    so use the glass weights: kappa_t = sum_i ngal_ti sum_{j<=i} q_ij delta_j -> C_N = sum_j (sum_{i>=j} ngal_ti
    q_ij)^2 / nbar_j, with q_ij obtained by feeding unit 'delta' (monopole) planes."""
    n = len(shells)
    conv = glass.lensing.MultiPlaneConvergence(Cosmology.from_camb(pars_camb))
    # q_ij: kappa of plane i from a unit uniform delta in shell j (linear response, monopole map of 12 pixels)
    Q = np.zeros((n, n))
    for j in range(n):
        conv = glass.lensing.MultiPlaneConvergence(Cosmology.from_camb(pars_camb))
        for i in range(n):
            conv.add_window(np.full(12, 1.0 if i == j else 0.0), shells[i])
            Q[i, j] = conv.kappa.mean()
    W = ngal @ Q                                   # (ntomo, n): weight of shell j in bin t
    return (W**2 / nbar_sr[None, :]).sum(1), W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', choices=['cosmogrid', 'gower'], required=True)
    ap.add_argument('paths', nargs='+', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--nproc', type=int, default=32)
    ap.add_argument('--label-prefix', default='')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    nzd = np.load(NZ, allow_pickle=True).item()
    z, nz = np.asarray(nzd['z_rebinned']), np.asarray(nzd['nz_rebinned'])
    theory_cache = {}
    for path in args.paths:
        t = {}
        t0 = time.time()
        if args.kind == 'cosmogrid':
            label = args.label_prefix + str(path).split('/raw/', 1)[1].replace('/', '__')
            if (args.out/f'{label}.npz').exists():
                continue
            row = cga.metainfo_row(path)
            sp, meta = cga.sims_parameters_from_row(row)
            shells_info, _ = cga.shells_info_from_table(cga.load_shell_table(path), sp)
            counts, t['read'] = cga.read_counts(path)
            nside_in = hp.npix2nside(counts.shape[1])
            nbar = counts.reshape(len(counts), -1).mean(1, dtype=np.float64)*hp.nside2npix(nside_in)/(4*np.pi)
            t1 = time.time()
            lo = cga.downgrade_counts(counts, NSIDE, nproc=args.nproc)
            del counts
            density = np.array([lo[i]/lo[i].mean() - 1 if lo[i].mean() > 0 else 0*lo[i] for i in range(len(lo))],
                               np.float32)
            del lo
            t['downgrade'] = time.time() - t1
            key = meta['path_par']
        else:
            label = args.label_prefix + 'gower__' + path.parent.name + '__' + path.name
            if (args.out/f'{label}.npz').exists():
                continue
            sp, cb = read_sims_params(str(path) + '/')
            meta = {'suite': 'GowerSt2', 'path': str(path)}
            shells_info = recover_shell_info(str(path/'z_values.txt'), max_z=49)
            density = np.load(path/'delta_1024.npy', mmap_mode='r')
            t['read'] = 0.0
            nbar = None
            key = 'gower_' + json.dumps({k: round(float(sp[k]), 6) for k in ('Omega_m', 'sigma_8', 'h', 'n_s')})
        cosmo_bundle = make_cosmo_bundle(sp) if args.kind == 'cosmogrid' else cb
        shells, steps, _ = build_shells(shells_info)
        _, shells_w, _, zeff, ngal = apply_nz_shifts_and_build_shells(z, nz, np.zeros(len(nz)), shells_info)
        ngal = np.asarray(ngal)
        if ngal.shape[0] != len(nz):
            ngal = ngal.T
        t1 = time.time()
        kt = kappa_bins(density, shells, cosmo_bundle['pars_camb'], ngal)
        if args.kind == 'gower':
            t['read'] = time.time() - t1
        t['kappa'] = time.time() - t1
        t1 = time.time()
        cls = np.array([hp.anafast(k, lmax=LMAX, use_pixel_weights=False, iter=0) for k in kt])
        stats = {b: hos(kt[b]) for b in range(len(kt))}
        t['stats'] = time.time() - t1
        if key not in theory_cache:
            t1 = time.time()
            theory_cache[key] = theory_cls(sp, cosmo_bundle, z, nz)
            t['theory'] = time.time() - t1
        cth = theory_cache[key]
        sn = None
        if nbar is not None:
            sn, _ = shot_noise(nbar, shells, cosmo_bundle['pars_camb'], ngal)
        out = dict(cl=cls, cl_theory=cth, pixwin=hp.pixwin(NSIDE, lmax=LMAX),
                   sims_parameters=json.dumps({k: (float(v) if np.isscalar(v) else str(v)) for k, v in sp.items()}),
                   meta=json.dumps(meta), timings=json.dumps(t), fwhm=np.array(FWHM), nus=np.array(NUS))
        if sn is not None:
            out['shot_noise_cl'] = sn
        for b in stats:
            for f in FWHM:
                for k, v in stats[b][f].items():
                    out[f'hos_b{b}_f{int(f)}_{k}'] = v
        np.savez(args.out/f'{label}.npz', **out)
        print(label, 'done in %.0f s' % (time.time() - t0), json.dumps(t), flush=True)
        del density, kt


if __name__ == '__main__':
    main()
