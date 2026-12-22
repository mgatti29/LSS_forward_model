#!/usr/bin/env python3
"""Halo-model estimate of the tSZ power that the CosmoGrid halo lightcone cannot carry (mass floor and z < 1).

The painter reference (tsz_independent_v1, validated on FLAMINGO) paints M_FoF > 1e13 Msun at z < 1.5.  The CosmoGrid
campaign halo lightcone holds FoF halos with >= 151 particles (floor 151 m_p = 10^12.81-10^13.61 Msun over the grid)
and M_FoF > 1e13 at z < 1 (production max_z_halo_catalog = 1).  For each grid cosmology this computes C_l^yy and
C_l^{y kappa_CMB} (Limber, 1-halo + 2-halo) for nested FoF mass thresholds and z_max and reports the missing fractions.

Model (fractions only; amplitude is not used): Tinker08 mass function and Tinker10 bias at 200c, Arnaud+10 GNFW
pressure (CCL, hydrostatic bias 0.8) evaluated at M500c from M200c via NFW/Duffy08, NFW matter profile; CAMB linear
P(k).  FoF -> M200c: constant shift DLOG_FOF (-0.095 dex, the package analytic relation at log M 13-13.6, z 0-1,
KB tsz/y-map-construction/fof-vs-so-halo-mass); the FoF cut is treated as a sharp M200c cut (FoF scatter ignored).
Floor: 151 m_p, m_p = Omega_m rho_crit,0 (900/h Mpc)^3 / 832^3 (reports/baryonification/floor_units.json).

usage: hm_completeness.py OUT.json [--n N] [--nproc P]     (N random grid cosmologies + the 16 pilots)
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np

META = '/global/cfs/cdirs/des/cosmogrid/CosmoGridV1_metainfo.h5'
PILOTS = Path(__file__).resolve().parents[1]/'production'/'manifests'/'cg_aux_v1_smallbatch16.txt'
DLOG_FOF = -0.095
G = 4.30091e-9
ELL = np.unique(np.round(np.geomspace(30, 6000, 60)).astype(int))
BANDS = [(100, 300), (300, 1000), (1000, 2000), (2000, 4000)]
MCUTS = {'m12p0': 12.0, 'm13p0': 13.0, 'floor': None, 'm13p61': 13.61}
ZMAX = [1.0, 1.5, 2.0, 3.0]


def floor_log10(row):
    h = row['H0']/100.
    rho = 3*(100*h)**2/(8*np.pi*G)
    return np.log10(151*row['Om']*rho*(row['box_size_Mpc_over_h']/h)**3/row['n_particles'])


def one(row):
    import pyccl as ccl
    h = row['H0']/100.
    cosmo = ccl.Cosmology(Omega_c=row['O_cdm'], Omega_b=row['Ob'], h=h, sigma8=row['s8'], n_s=row['ns'],
                          w0=row['w0'], wa=0.0, m_nu=[row['m_nu']]*3, mass_split='equal',
                          transfer_function='boltzmann_camb', matter_power_spectrum='linear')
    md200, md500 = ccl.halos.MassDef200c, ccl.halos.MassDef500c
    hmf = ccl.halos.MassFuncTinker08(mass_def=md200)
    hbf = ccl.halos.HaloBiasTinker10(mass_def=md200)
    conc = ccl.halos.ConcentrationDuffy08(mass_def=md200)
    tr = ccl.halos.mass_translator(mass_in=md200, mass_out=md500, concentration=conc)
    py = ccl.halos.HaloProfilePressureGNFW(mass_def=md500)
    pm = ccl.halos.HaloProfileNFW(mass_def=md200, concentration=conc)
    lM = np.linspace(11.0, 16.0, 121)
    M = 10**lM
    dlM = lM[1] - lM[0]
    zz = np.linspace(0.0, 3.05, 123)[::-1]
    a_arr = 1/(1 + zz)
    lk = np.linspace(np.log(1e-4), np.log(50.), 160)
    k = np.exp(lk)
    rho_m = ccl.rho_x(cosmo, 1.0, 'matter', is_comoving=True)
    fl = floor_log10(row)
    cuts = {n: (fl if v is None else v) + DLOG_FOF for n, v in MCUTS.items()}
    shp = (len(a_arr), len(k))
    P = {n: {'yy': np.zeros(shp), 'ym': np.zeros(shp)} for n in cuts}
    for ia, a in enumerate(a_arr):
        dn = hmf(cosmo, M, a)                        # dn/dlog10M
        b = hbf(cosmo, M, a)
        M5 = tr(cosmo, M, a)
        uy = py.fourier(cosmo, k, M5, a)             # (nM, nk)
        um = pm.fourier(cosmo, k, M, a)/rho_m        # includes M
        plin = ccl.linear_matter_power(cosmo, k, a)
        Im = np.sum((dn*b)[:, None]*um, 0)*dlM
        Im = Im + (1 - np.sum(dn*b*M/rho_m)*dlM)     # mass below the grid: unit large-scale matter bias
        for n, c in cuts.items():
            w = (lM >= c)*dn*dlM
            Iy = np.sum((w*b)[:, None]*uy, 0)
            P[n]['yy'][ia] = np.sum(w[:, None]*uy*uy, 0) + plin*Iy*Iy
            P[n]['ym'][ia] = np.sum(w[:, None]*uy*um, 0) + plin*Iy*Im
    kap = ccl.CMBLensingTracer(cosmo, z_source=1100.)
    out = {}
    for n in cuts:
        pyy = ccl.Pk2D(a_arr=a_arr, lk_arr=lk, pk_arr=P[n]['yy'], is_logp=False, extrap_order_lok=1,
                       extrap_order_hik=1)
        pym = ccl.Pk2D(a_arr=a_arr, lk_arr=lk, pk_arr=P[n]['ym'], is_logp=False, extrap_order_lok=1,
                       extrap_order_hik=1)
        for zm in ZMAX:
            ty = ccl.tSZTracer(cosmo, z_max=zm)
            out[f'{n}_z{zm}'] = dict(yy=ccl.angular_cl(cosmo, ty, ty, ELL, p_of_k_a=pyy).tolist(),
                                     yk=ccl.angular_cl(cosmo, ty, kap, ELL, p_of_k_a=pym).tolist())
    return dict(path=row['path_sim'].decode(), Om=float(row['Om']), s8=float(row['s8']), h=h,
                log10_floor_fof=float(fl), cl=out)


def band(cl, lo, hi):
    m = (ELL >= lo) & (ELL < hi)
    return float(np.mean(np.asarray(cl)[m]*ELL[m]**2))     # l^2-weighted band (flat in l^2 C_l)


def main():
    out = Path(sys.argv[1])
    n = int(sys.argv[sys.argv.index('--n') + 1]) if '--n' in sys.argv else 200
    nproc = int(sys.argv[sys.argv.index('--nproc') + 1]) if '--nproc' in sys.argv else 64
    with h5py.File(META, 'r') as f:
        S = f['simulations/all'][:]
    paths = np.array([p.decode() for p in S['path_sim']])
    grid = np.flatnonzero([('/grid/' in p) and p.rstrip('/').endswith('run_0') for p in paths])
    rng = np.random.default_rng(20261221)
    pick = set(rng.choice(grid, size=min(n, len(grid)), replace=False).tolist())
    pil = [l.split('/raw/')[1].rstrip('/') for l in PILOTS.read_text().split()]
    for i in grid:
        if any(paths[i].rstrip('/').endswith(p) for p in pil):
            pick.add(int(i))
    rows = [S[i] for i in sorted(pick)]
    # all-grid floor distribution (cheap)
    floors = np.array([floor_log10(S[i]) for i in grid])
    with Pool(nproc) as p:
        res = p.map(one, rows)
    summ = {}
    for key, num, den in [('floor_vs_ref_z1.5', 'floor_z1.5', 'm13p0_z1.5'),
                          ('zmax1_vs_ref', 'm13p0_z1.0', 'm13p0_z1.5'),
                          ('cg_lightcone_vs_ref', 'floor_z1.0', 'm13p0_z1.5'),
                          ('common13.61_z1_vs_ref', 'm13p61_z1.0', 'm13p0_z1.5'),
                          ('cg_lightcone_vs_all_z3', 'floor_z1.0', 'm12p0_z3.0'),
                          ('ref_vs_all_z3', 'm13p0_z1.5', 'm12p0_z3.0'),
                          ('z1.5_vs_z3_m13', 'm13p0_z1.5', 'm13p0_z3.0'),
                          ('z2_vs_z3_m13', 'm13p0_z2.0', 'm13p0_z3.0'),
                          ('m12_vs_m13_z1.5', 'm13p0_z1.5', 'm12p0_z1.5')]:
        for stat in ('yy', 'yk'):
            for lo, hi in BANDS:
                r = np.array([band(x['cl'][num][stat], lo, hi)/band(x['cl'][den][stat], lo, hi) for x in res])
                fl = np.array([x['log10_floor_fof'] for x in res])
                summ[f'{key}|{stat}|{lo}-{hi}'] = dict(
                    median=float(np.median(r)), p5=float(np.percentile(r, 5)), p95=float(np.percentile(r, 95)),
                    min=float(r.min()), max=float(r.max()),
                    corr_floor=float(np.corrcoef(fl, r)[0, 1]) if r.std() > 0 else 0.0)
    out.write_text(json.dumps(dict(
        description=__doc__, ell=ELL.tolist(), bands=BANDS, dlog_fof=DLOG_FOF,
        grid_floor_log10=dict(min=float(floors.min()), median=float(np.median(floors)), max=float(floors.max()),
                              frac_above_13=float(np.mean(floors > 13.0))),
        n_cosmologies=len(res), summary=summ, per_cosmology=res), indent=1))
    for k, v in summ.items():
        print(f'{k:45s} median {v["median"]:.3f}  p5-p95 {v["p5"]:.3f}-{v["p95"]:.3f}  min {v["min"]:.3f} '
              f'max {v["max"]:.3f}  corr(floor) {v["corr_floor"]:+.2f}')


if __name__ == '__main__':
    main()
