#!/usr/bin/env python3
"""Continuous painter window u_l(M200c, z) [sr]: Hankel transform of the painter's own projected y profile
(prs.projected, exactly what PaintProfilesShell samples at pixel centres; includes the HealPixel kernel), divided by the
HEALPix pixel window to match the pixwin-deconvolved map spectra.  Replaces hm_window.py, whose single pole-centred paint
is position-biased for compact halos (pixel sampling conserves Y only on average over positions).
usage: hm_window2.py SPJSON OUT.npz"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/pscratch/sd/m/mgatti/CMBLensForge_tsz'); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cg_tsz as T
import pyccl as ccl
import healpy as hp
from scipy.special import j0
from cmblensforge.tsz import painter as P
NS, LMAX = 1024, 2000
LM = np.arange(13.5, 15.76, 0.25)
ZG = np.array([0.005, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5])
spj = json.loads(Path(sys.argv[1]).read_text()); sp = spj.get('sims_parameters', spj)
cfg = P.load_config(T.core.PAINTER_CONFIG)
theta = [cfg['free_parameters'][k]['fiducial'] for k in P.FREE]
cc, cd, _ = T.cosmology(sp)
bp = P.build_params(theta, cfg)
prs = P.pressure_profile(bp, cc, NS, 1.5)
cosmo = ccl.Cosmology(Omega_c=cd['Omega_m'] - cd['Omega_b'], Omega_b=cd['Omega_b'], h=cd['h'], sigma8=cd['sigma8'], n_s=cd['n_s'],
                      w0=cd['w0'], wa=cd['wa'], matter_power_spectrum='linear', extra_parameters={"camb": {"dark_energy_model": "ppf"}})
pw = hp.pixwin(NS, lmax=LMAX)
ell = np.arange(LMAX + 1)
U = np.zeros((len(LM), len(ZG), LMAX + 1), np.float32)
for j, z in enumerate(ZG):
    a = 1/(1 + z); D = ccl.angular_diameter_distance(cosmo, a)
    for i, lm in enumerate(LM):
        R = ccl.halos.MassDef200c.get_radius(cosmo, 10**lm, a)
        t = np.geomspace(1e-7, R*bp['epsilon_max']/D, 3000)
        y = np.nan_to_num(prs.projected(cosmo, t*D/a, 10**lm, a))
        wgt = 2*np.pi*t*y*np.gradient(t)
        u = np.array([(wgt*j0(l*t)).sum() for l in ell])
        U[i, j] = u/pw
print('done', sys.argv[2], flush=True)
np.savez(sys.argv[2], logM=LM, z=ZG, U=U)
