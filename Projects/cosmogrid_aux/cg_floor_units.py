#!/usr/bin/env python3
"""CosmoGrid FoF mass floor in the units of the production baryon mass cut, over the whole grid, and a mass-function
proxy of the cosmology dependence of a fixed common cut.

Units: halo_inputs.fof_mass_unit_Msun = rho_crit,0(h) L_Mpc^3 in Msun (no h), so the catalogue log_M and the production
BARYONS['mass_cut'] = 13.0 are log10 M_FoF/Msun (the 'Msun/h' in halos.load_halo_catalog's docstring is a label only;
no h conversion is applied anywhere on that path).  The FoF floor (nMinMembers 150 + 1, PKDGRAV keeps > 150) is
151 m_p with m_p = Omega_m rho_crit,0 L^3 / N_p (all matter in particles, incl. massive neutrinos as in CosmoGrid?
checked against the decoded catalogue: the minimum log_M of a pilot halo lightcone).

Proxy (no simulation): fraction of the halo mass density in 10^13 < M < 10^cut relative to M > 10^13 (Tinker08 FoF-like
mass function in pyccl, Eisenstein-Hu P(k), z = 0.2, 0.5, 0.8), 500 random grid cosmologies; scaled by the Gower measured loss this indicates how the
lost baryon suppression varies across the grid at a fixed cut.
Output: reports/baryonification/floor_units.json
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cg_adapter as cga                                     # noqa: E402

G = 4.30091e-9                                               # Mpc Msun^-1 (km/s)^2


def rho_crit0(h):
    return 3*(100*h)**2/(8*np.pi*G)                          # Msun/Mpc^3


def main():
    with h5py.File(cga.META, 'r') as f:
        sims = f['simulations/all'][:]
    paths = np.array([s.decode() for s in sims['path_sim']])
    grid = np.array(['/grid/' in p and p.rstrip('/').endswith('run_0') for p in paths])
    S = sims[grid]
    h = S['H0']/100.
    L = S['box_size_Mpc_over_h']/h
    Np = S['n_particles'].astype(float)
    mp_all = S['Om']*rho_crit0(h)*L**3/Np
    mp_cb = (S['Om'] - S['O_nu'])*rho_crit0(h)*L**3/Np
    res = dict(n_grid=int(grid.sum()), n_particles=sorted(set(int(x) for x in Np)),
               box_Mpc_over_h=sorted(set(float(x) for x in S['box_size_Mpc_over_h'])))
    for name, mp in (('Om', mp_all), ('Om_minus_Onu', mp_cb)):
        f = np.log10(151*mp)
        res[f'log10_floor151_{name}'] = dict(min=float(f.min()), max=float(f.max()), median=float(np.median(f)),
                                            p99=float(np.percentile(f, 99)))
    # check against the decoded catalogue of the pilot cosmology
    pil = Path('/pscratch/sd/m/mgatti/cosmogrid_aux/v0_pilot/mocks/grid/cosmo_172798/run_0/halo_lightcone_bary.parquet')
    k = np.flatnonzero(np.char.find(paths.astype(str), 'grid/cosmo_172798/run_0') >= 0)[0]
    row = sims[k]
    hh, LL, NN = row['H0']/100., row['box_size_Mpc_over_h']/(row['H0']/100.), float(row['n_particles'])
    logM = pd.read_parquet(pil, columns=['log_M'])['log_M'].to_numpy()/1000.
    res['pilot_cosmo_172798'] = dict(min_log_M_catalogue=float(logM.min()),
                                     log10_151mp_Om=float(np.log10(151*row['Om']*rho_crit0(hh)*LL**3/NN)),
                                     log10_151mp_Om_minus_Onu=float(np.log10(151*(row['Om'] - row['O_nu'])
                                                                              *rho_crit0(hh)*LL**3/NN)))
    # mass-function proxy across the grid
    import pyccl as ccl
    cuts = [13.55, 13.61]
    zs = [0.2, 0.5, 0.8]
    lm = np.linspace(13.0, 16.0, 301)
    out = {c: [] for c in cuts}
    pars = []
    sub = S[np.random.default_rng(0).choice(len(S), 500, replace=False)]   # 500 random grid points (EH P(k))
    for r in sub:
        c = ccl.Cosmology(Omega_c=float(r['O_cdm']), Omega_b=float(r['Ob']), h=float(r['H0'])/100.,
                          sigma8=float(r['s8']), n_s=float(r['ns']), w0=float(r['w0']),
                          m_nu=float(3*r['m_nu']), transfer_function='eisenstein_hu')
        mf = ccl.halos.MassFuncTinker08(mass_def=ccl.halos.MassDef200m)
        fr = {cc: [] for cc in cuts}
        for z in zs:
            M = 10**lm                                        # Msun (pyccl masses are Msun, no h)
            dn = mf(c, M, 1/(1 + z))                          # dn/dlog10M  [Mpc^-3]
            rhoM = dn*M
            tot = np.trapz(rhoM, lm)
            for cc in cuts:
                sel = lm <= cc
                fr[cc].append(np.trapz(rhoM[sel], lm[sel])/tot)
        for cc in cuts:
            out[cc].append(float(np.mean(fr[cc])))
        pars.append((float(r['Om']), float(r['s8'])))
    pars = np.array(pars)
    fid = np.argmin((pars[:, 0] - 0.26)**2/0.01 + (pars[:, 1] - 0.84)**2/0.01)
    for cc in cuts:
        a = np.array(out[cc])
        res[f'mass_fraction_13_to_{cc}'] = dict(
            median=float(np.median(a)), p5=float(np.percentile(a, 5)), p95=float(np.percentile(a, 95)),
            min=float(a.min()), max=float(a.max()), near_fiducial=float(a[fid]),
            corr_Om=float(np.corrcoef(a, pars[:, 0])[0, 1]), corr_s8=float(np.corrcoef(a, pars[:, 1])[0, 1]))
    np.savez('/pscratch/sd/m/mgatti/cosmogrid_aux/reports_data/floor_proxy.npz', pars=pars,
             **{f'frac_{c}': np.array(out[c]) for c in cuts})
    o = HERE/'reports'/'baryonification'/'floor_units.json'
    o.write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
