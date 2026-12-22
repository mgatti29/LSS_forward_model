#!/usr/bin/env python3
"""DEV (audit item a): does the analytic FoF -> M200c conversion bias the halo abundance in a cosmology-dependent way?

For each run: z < 1.5 halo lightcone (cg_tsz_core.build_lightcone, or an existing one), then full-sky counts per
(z bin, log10 M bin) compared with CCL theory (CAMB linear P(k), comoving volume of the z bin):
  FoF      catalogue M_FoF            vs Watson13 (FoF b = 0.2)
  conv_A   painter conversion (fof_to_mdelta with Omega_m = Omega_m0 at all z, as in production)  vs Tinker08 200c
  conv_B   same with Omega_m(z) (rho_c/rho_m = 1/Omega_m(z))                                      vs Tinker08 200c
plus B/A of sum M200c^(5/3) (<y>, 2-halo) and sum M200c^(10/3) (1-halo yy) per z bin.
usage: mf_conversion_test.py OUT.json ROOT RUN:LIGHTCONE_OR_- [...]   ('-' = rebuild into OUT dir, then delete)
"""
import json
import shutil
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cg_tsz_core as core                                                        # noqa: E402
import cg_tsz as T                                                                # noqa: E402

ZB = [(0.1, 0.5), (0.5, 1.0), (1.0, 1.5)]
MB = np.array([13.6, 13.8, 14.0, 14.25, 14.5, 15.0])
_G = {}


def _row_B(i):
    from LSS_forward_model.halos import infer_overdensity_from_fof, fof_to_mdelta
    sp, cc, lg, zg, omz = _G['sp'], _G['cc'], _G['lg'], _G['zg'], _G['omz']
    h = float(sp['h'])
    M_ = 10.0**lg[i]
    row = np.empty(len(zg))
    for j, z_ in enumerate(zg):
        D, c = infer_overdensity_from_fof(M_, M_*h, z=z_, conc_corr_factor=True, cosmo=cc)
        row[j] = fof_to_mdelta(M_, D, c, Delta_target=200, ref_density='crit', Omega_m=omz[j], H0=sp['h']*100.0)
    return i, row


def interp_B(sp, colp, cosmo_ccl):
    from colossus.cosmology import cosmology as cc
    from colossus.halo import concentration
    from scipy.interpolate import RegularGridInterpolator
    import pyccl as ccl
    cc.addCosmology('cg_tsz_b', colp)
    cc.setCosmology('cg_tsz_b', persistence='')
    concentration.concentration(1e14, '200c', 0.5, model='ishiyama21')
    lg, zg = np.linspace(12, 15.5, 200), np.linspace(0, 1.5, 200)
    omz = np.array([ccl.omega_x(cosmo_ccl, 1/(1 + z), 'matter') for z in zg])
    _G.update(sp=sp, cc=cc, lg=lg, zg=zg, omz=omz)
    grid = np.empty((200, 200))
    with get_context('fork').Pool(64) as p:
        for i, r in p.imap_unordered(_row_B, range(200)):
            grid[i] = r
    return RegularGridInterpolator((lg, zg), grid, bounds_error=False, fill_value=None)


def theory_counts(cosmo, mf, zlo, zhi, mlo, mhi):
    import pyccl as ccl
    zs = np.linspace(zlo, zhi, 25)
    lm = np.linspace(mlo, mhi, 12)
    dV = np.array([4*np.pi*ccl.comoving_radial_distance(cosmo, 1/(1 + z))**2 *
                   ccl.physical_constants.CLIGHT_HMPC/cosmo['h']/ccl.h_over_h0(cosmo, 1/(1 + z)) for z in zs])
    n = np.array([np.trapz(mf(cosmo, 10**lm, 1/(1 + z)), lm) for z in zs])
    return float(np.trapz(dV*n, zs))


def main():
    import pyccl as ccl
    out, root = Path(sys.argv[1]), Path(sys.argv[2])
    res = {}
    for spec in sys.argv[3:]:
        run, lcp = spec.split(':')
        run = Path(run)
        tmp = None
        if lcp == '-':
            tmp = out.parent/f'mf_tmp_{run.parts[-2]}'
            lcp, _ = core.build_lightcone(run, tmp, root=root, zmax=1.5)
        h = T.load_halos(lcp)
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
        sp = json.loads((core.gen_dir(run)/'cosmogrid_meta.json').read_text())['sims_parameters']
        cosmo_lin, _, colp = T.cosmology(sp)
        cosmo = ccl.Cosmology(Omega_c=sp['Omega_cdm'], Omega_b=sp['Omega_b'], h=sp['h'], sigma8=sp['sigma_8'],
                              n_s=sp['n_s'], w0=sp['w0'], m_nu=[sp['m_nu']/3]*3, mass_split='equal',
                              transfer_function='boltzmann_camb', matter_power_spectrum='linear')
        sel = (h['z'] < 1.5) & (h['M'] > 1e13)
        M, z = h['M'][sel], h['z'][sel]
        A = T.fof_to_m200c_interpolator(sp, colp, nproc=64)(np.column_stack([np.log10(M), z]))
        B = interp_B(sp, colp, cosmo_lin)(np.column_stack([np.log10(M), z]))
        t08 = ccl.halos.MassFuncTinker08(mass_def=ccl.halos.MassDef200c)
        w13 = ccl.halos.MassFuncWatson13(mass_def=ccl.halos.MassDef('fof', 'matter'))
        r = dict(Om=sp['Omega_m'], s8=sp['sigma_8'], log10_floor=float(np.log10(M.min())), bins={})
        for zlo, zhi in ZB:
            mz = (z >= zlo) & (z < zhi)
            row = {}
            for a, b in zip(MB[:-1], MB[1:]):
                k = f'{a:.2f}-{b:.2f}'
                nf = np.sum((np.log10(M[mz]) >= a) & (np.log10(M[mz]) < b))
                na = np.sum((np.log10(A[mz]) >= a) & (np.log10(A[mz]) < b))
                nb = np.sum((np.log10(B[mz]) >= a) & (np.log10(B[mz]) < b))
                tw, tt = theory_counts(cosmo, w13, zlo, zhi, a, b), theory_counts(cosmo, t08, zlo, zhi, a, b)
                row[k] = dict(n_fof=int(nf), fof_over_W13=nf/tw, n_A=int(na), A_over_T08=na/tt, B_over_T08=nb/tt)
            m5a, m5b = np.sum(A[mz]**(5/3)), np.sum(B[mz]**(5/3))
            m10a, m10b = np.sum(A[mz]**(10/3)), np.sum(B[mz]**(10/3))
            row['B_over_A_sumM5_3'] = float(m5b/m5a)
            row['B_over_A_sumM10_3'] = float(m10b/m10a)
            row['median_dlog_A'] = float(np.median(np.log10(A[mz]/M[mz])))
            row['median_dlog_B'] = float(np.median(np.log10(B[mz]/M[mz])))
            r['bins'][f'z{zlo}-{zhi}'] = row
        res[run.parts[-2]] = r
        print(run.parts[-2], f"Om {r['Om']:.3f} s8 {r['s8']:.3f}", flush=True)
        for zk, row in r['bins'].items():
            print(f'  {zk}: dlogA {row["median_dlog_A"]:+.3f} dlogB {row["median_dlog_B"]:+.3f} '
                  f'B/A M^5/3 {row["B_over_A_sumM5_3"]:.3f} M^10/3 {row["B_over_A_sumM10_3"]:.3f}', flush=True)
            for k, v in row.items():
                if isinstance(v, dict):
                    print(f'    {k}: N {v["n_fof"]:7d} FoF/W13 {v["fof_over_W13"]:.2f}  A/T08 {v["A_over_T08"]:.2f}  '
                          f'B/T08 {v["B_over_T08"]:.2f}', flush=True)
    out.write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
