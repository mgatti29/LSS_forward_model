#!/usr/bin/env python3
"""Painter single-halo harmonic window u_l(M200c, z) [sr] (u_0 = Y) for the FIDUCIAL FLAMINGO parameters in one
cosmology: paint one halo at the north pole on an NSIDE-1024 map with the production chain and take a_l0 (axisymmetric:
u_l = sqrt(4 pi/(2l+1)) a_l0), divided by the HEALPix pixel window (the measured spectra are pixwin-deconvolved too).
usage: hm_window.py SPJSON OUT.npz"""
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, '/pscratch/sd/m/mgatti/CMBLensForge_tsz')
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cg_tsz as T                                                               # noqa: E402
from cmblensforge.tsz import painter as P                                       # noqa: E402

NS, LMAX = 1024, 2000
LM = np.arange(13.5, 15.76, 0.25)
ZG = np.array([0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5])
G = {}


def one(ij):
    import BaryonForge as bfn
    import healpy as hp
    i, j = ij
    cat = bfn.utils.HaloLightConeCatalog(np.array([0.0]), np.array([90.0]), np.array([10**LM[i]]), np.array([ZG[j]]),
                                         cosmo=G['cdict'])
    sh = bfn.utils.LightconeShell(np.zeros(hp.nside2npix(NS)), cosmo=G['cdict'])
    r = bfn.Runners.PaintProfilesShell(cat, sh, epsilon_max=G['bpar']['epsilon_max'], model=G['prs'], verbose=False)
    m = np.asarray(r.process(), np.float64)
    # axisymmetric about the pole: ring sums, then u_l = sum_rings y_ring Omega_pix P_l(cos theta)  (no healpy SHT in
    # forked workers: it deadlocked)
    nz = np.flatnonzero(m)
    th, _ = hp.pix2ang(NS, nz)
    ut, inv = np.unique(np.round(th, 12), return_inverse=True)
    yr = np.bincount(inv, weights=m[nz])*hp.nside2pixarea(NS)
    x = np.cos(ut)
    u = np.zeros(LMAX + 1)
    p0, p1 = np.ones_like(x), x.copy()
    u[0], u[1] = yr.sum(), (yr*p1).sum()
    for l in range(2, LMAX + 1):
        p0, p1 = p1, ((2*l - 1)*x*p1 - (l - 1)*p0)/l
        u[l] = (yr*p1).sum()
    u = u/G['pw']
    return i, j, u, m.sum()*hp.nside2pixarea(NS)


def main():
    import healpy as hp
    spj = json.loads(Path(sys.argv[1]).read_text())
    sp = spj.get('sims_parameters', spj)
    cfg = P.load_config(T.core.PAINTER_CONFIG)
    theta = [cfg['free_parameters'][k]['fiducial'] for k in P.FREE]
    cosmo_ccl, cdict, _ = T.cosmology(sp)
    bpar = P.build_params(theta, cfg)
    G.update(cdict=cdict, bpar=bpar, prs=P.pressure_profile(bpar, cosmo_ccl, NS, 1.5), pw=hp.pixwin(NS, lmax=LMAX))
    U = np.zeros((len(LM), len(ZG), LMAX + 1), np.float32)
    Y = np.zeros((len(LM), len(ZG)))
    with get_context('fork').Pool(64) as p:
        for i, j, u, y in p.imap_unordered(one, [(i, j) for i in range(len(LM)) for j in range(len(ZG))]):
            U[i, j], Y[i, j] = u, y
    np.savez(sys.argv[2], logM=LM, z=ZG, U=U, Ysum=Y)
    print(sys.argv[2], 'u0/Ysum range', np.nanmin(U[..., 0]/Y), np.nanmax(U[..., 0]/Y), flush=True)


if __name__ == '__main__':
    main()
