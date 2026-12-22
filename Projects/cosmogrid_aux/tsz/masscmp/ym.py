#!/usr/bin/env python3
"""Integrated Compton Y(M200c, z) [sr] of ONE halo with the painter chain at the FIDUCIAL FLAMINGO parameters, for a
given cosmology: paint a single halo at (0, 0) on a NSIDE-512 map and sum (the pixel kernel conserves the integral).
usage: ym.py SPJSON OUT.npz"""
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, '/pscratch/sd/m/mgatti/CMBLensForge_tsz')
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cg_tsz as T                                                               # noqa: E402
from cmblensforge.tsz import painter as P                                       # noqa: E402

NS = 512
LM = np.arange(13.25, 15.76, 0.25)
ZG = np.array([0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.49])
G = {}


def one(ij):
    import BaryonForge as bfn
    import healpy as hp
    i, j = ij
    cat = bfn.utils.HaloLightConeCatalog(np.array([0.0]), np.array([0.0]), np.array([10**LM[i]]), np.array([ZG[j]]),
                                         cosmo=G['cdict'])
    sh = bfn.utils.LightconeShell(np.zeros(hp.nside2npix(NS)), cosmo=G['cdict'])
    r = bfn.Runners.PaintProfilesShell(cat, sh, epsilon_max=G['bpar']['epsilon_max'], model=G['prs'], verbose=False)
    m = np.asarray(r.process(), np.float64)
    return i, j, m.sum()*hp.nside2pixarea(NS)


def main():
    spj = json.loads(Path(sys.argv[1]).read_text())
    sp = spj.get('sims_parameters', spj)
    cfg = P.load_config(T.core.PAINTER_CONFIG)
    theta = [cfg['free_parameters'][k]['fiducial'] for k in P.FREE]
    cosmo_ccl, cdict, _ = T.cosmology(sp)
    bpar = P.build_params(theta, cfg)
    G.update(cdict=cdict, bpar=bpar, prs=P.pressure_profile(bpar, cosmo_ccl, NS, 1.5))
    Y = np.zeros((len(LM), len(ZG)))
    with get_context('fork').Pool(64) as p:
        for i, j, v in p.imap_unordered(one, [(i, j) for i in range(len(LM)) for j in range(len(ZG))]):
            Y[i, j] = v
    np.savez(sys.argv[2], logM=LM, z=ZG, Y=Y)
    print(sys.argv[2], Y[::4, ::4], flush=True)


if __name__ == '__main__':
    main()
