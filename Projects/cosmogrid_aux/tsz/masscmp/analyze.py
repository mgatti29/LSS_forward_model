#!/usr/bin/env python3
"""Mass-definition comparison (2026-12-22): spectra, halo mass functions, Y-M / dY/dlnM, implied FoF->M200c shifts.
usage: analyze.py OUTROOT [spectra|hmf|all]
Spectra (NSIDE 1024 painted maps, lmax 2000, y pixel window deconvolved; kappa maps all ~NSIDE-1024 window, deconvolved
with pixwin(1024)): yy, y x kappa_WL (DES Y3 bins 1-4), y x kappa_CMB, in bands; ratios printed against references.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import cg_tsz as T                                                               # noqa: E402

O = Path(sys.argv[1])
MODE = sys.argv[2] if len(sys.argv) > 2 else 'all'
LMAX = 2000
BANDS = [(100, 300), (300, 600), (600, 1000), (1000, 1500), (1500, 2000)]
NS = 1024
ZB = [(0.1, 0.5), (0.5, 1.0), (1.0, 1.5)]
LMB = np.array([13.7, 13.9, 14.1, 14.3, 14.5, 14.75, 15.0, 15.5])


def kappas():
    K = {'F': (np.load('/pscratch/sd/m/mgatti/bcm_tsz/kappa_dmo.npz')['k'],
               np.load('/pscratch/sd/m/mgatti/bcm_tsz/kappa_cmb_flamingo.npz')['L1_m9_DMO']),
         'B': (np.load('/pscratch/sd/m/mgatti/tsz_massdef_study/big/kappa_wl_y3.npy'),
               np.load('/pscratch/sd/m/mgatti/tsz_massdef_study/big/kappa_highz.npy'))}
    for d in sorted((O/'cg').iterdir()):
        if (d/'kappa.npz').exists():
            k = np.load(d/'kappa.npz')
            if 'cmb' in k.files:
                K['CG_' + d.name] = (k['wl'], k['cmb'])
    return K


def band(cl):
    return np.array([cl[a:b].mean() for a, b in BANDS])


def spectra():
    import healpy as hp
    pw = hp.pixwin(NS, lmax=LMAX)
    pw2 = hp.pixwin(2048, lmax=LMAX)
    K = kappas()
    ak = {s: ([hp.map2alm(np.asarray(m, np.float64), lmax=LMAX) for m in wl], hp.map2alm(np.asarray(c, np.float64), lmax=LMAX))
          for s, (wl, c) in K.items()}
    res = {}
    f = O/'spectra.npz'
    if f.exists():
        res = dict(np.load(f))
    maps = sorted((O/'maps').glob('*.npy'))
    hyd = Path('/pscratch/sd/m/mgatti/flamingo_joint_calibration/strict_z1p5_feedback_y_targets_nside2048/'
               'HYDRO_FIDUCIAL_y_zlt1p5_nside2048.npy')
    todo = [(m.stem, m, pw) for m in maps] + [('F_hydro', hyd, pw2)]
    for name, path, p in todo:
        if f'{name}|yy' in res:
            continue
        sim = 'F' if name.startswith('F_') else 'B' if name.startswith('B_') else 'CG_' + '_'.join(name.split('_')[1:4])
        y = np.load(path).astype(np.float64)
        a = hp.almxfl(hp.map2alm(y, lmax=LMAX), 1/p)
        res[f'{name}|yy'] = band(hp.alm2cl(a))
        res[f'{name}|ymean'] = np.array([y.mean()])
        if sim in ak:
            wl, c = ak[sim]
            for i in range(4):
                res[f'{name}|yk{i+1}'] = band(hp.alm2cl(a, hp.almxfl(wl[i], 1/pw)))
            res[f'{name}|ykcmb'] = band(hp.alm2cl(a, hp.almxfl(c, 1/pw)))
        print('spectra', name, flush=True)
        np.savez(f, **res)
    return res


def theory_counts(cosmo, mf, zlo, zhi, mlo, mhi, nz=30, nm=15):
    import pyccl as ccl
    zs = np.linspace(zlo, zhi, nz)
    lm = np.linspace(mlo, mhi, nm)
    dV = np.array([4*np.pi*ccl.comoving_radial_distance(cosmo, 1/(1 + z))**2*ccl.physical_constants.CLIGHT_HMPC/cosmo['h']
                   / ccl.h_over_h0(cosmo, 1/(1 + z)) for z in zs])
    n = np.array([np.trapz(mf(cosmo, 10**lm, 1/(1 + z)), lm) for z in zs])
    return float(np.trapz(dV*n, zs))


def ccl_cosmo(sp):
    import pyccl as ccl
    return ccl.Cosmology(Omega_c=sp['Omega_cdm'], Omega_b=sp['Omega_b'], h=sp['h'], sigma8=sp['sigma_8'], n_s=sp['n_s'],
                         w0=sp['w0'], wa=sp.get('wa', 0.0), m_nu=[sp['m_nu']/3]*3, mass_split='equal',
                         transfer_function='boltzmann_camb', matter_power_spectrum='linear')


def samples():
    """(name, halos npz, sp, {massdef: key})"""
    spF = json.loads((O/'ref'/'sp_flamingo.json').read_text())
    S = [('F', O/'ref'/'flamingo'/'halos.npz', spF, {'fof': 'M', 'conv': 'M200c_conv'}),
         ('F_soap', O/'ref'/'flamingo_soap'/'halos.npz', spF, {'so': 'M200c_so'}),
         ('B', O/'ref'/'bigso'/'halos.npz', spF, {'fof': 'M', 'conv': 'M200c_conv', 'so': 'M200c_so'})]
    for d in sorted((O/'cg').iterdir()):
        if (d/'info.json').exists() and (d/'halos.npz').exists():
            S.append(('CG_' + d.name, d/'halos.npz', json.loads((d/'info.json').read_text())['sims_parameters'],
                      {'fof': 'M', 'conv': 'M200c_conv'}))
    return S


def ygrid(name):
    """Y(M200c, z) interpolator [sr] for this sample's cosmology."""
    from scipy.interpolate import RegularGridInterpolator
    cos = 'flamingo' if name[0] in 'FB' else name.split('_')[2]
    d = np.load(O/f'ym_{cos}.npz')
    f = RegularGridInterpolator((d['logM'], d['z']), np.log(d['Y']), bounds_error=False, fill_value=None)
    return lambda lm, z: np.exp(f(np.column_stack([lm, z])))


def hmf():
    import pyccl as ccl
    t08 = ccl.halos.MassFuncTinker08(mass_def=ccl.halos.MassDef200c)
    w13 = ccl.halos.MassFuncWatson13(mass_def=ccl.halos.MassDef('fof', 'matter'))
    out = {}
    f = O/'hmf.json'
    if f.exists():
        out = json.loads(f.read_text())
    for name, hp_, sp, mdefs in samples():
        if name in out:
            continue
        H = np.load(hp_)
        cosmo = ccl_cosmo(sp)
        Yf = ygrid(name) if (O/f"ym_{'flamingo' if name[0] in 'FB' else name.split('_')[2]}.npz").exists() else None
        r = dict(Om=sp['Omega_m'], s8=sp['sigma_8'], h=sp['h'], bins={}, dYdlogM={}, cum={})
        z = H['z']
        for zlo, zhi in ZB:
            zk = f'{zlo}-{zhi}'
            mz = (z >= zlo) & (z < zhi)
            th = {'t08': [theory_counts(cosmo, t08, zlo, zhi, a, b) for a, b in zip(LMB[:-1], LMB[1:])],
                  'w13': [theory_counts(cosmo, w13, zlo, zhi, a, b) for a, b in zip(LMB[:-1], LMB[1:])]}
            row = {'t08': th['t08'], 'w13': th['w13']}
            for md, key in mdefs.items():
                lm = np.log10(H[key][mz])
                row[md] = np.histogram(lm, LMB)[0].tolist()
                # cumulative counts at fixed thresholds (for abundance-matched shifts)
                thr = np.arange(13.7, 15.21, 0.05)
                r['cum'].setdefault(zk, {})[md] = [int(np.sum(lm >= t)) for t in thr]
                r['cum'][zk]['thr'] = thr.tolist()
                if Yf is not None:
                    Y = Yf(lm, z[mz])
                    hb = np.histogram(lm, LMB, weights=Y)[0]/(4*np.pi)/np.diff(LMB)
                    r['dYdlogM'].setdefault(zk, {})[md] = hb.tolist()
            if Yf is not None:                      # theory: T08 counts x Y at bin centre, z-integrated
                zs = np.linspace(zlo, zhi, 12)
                lmc = 0.5*(LMB[1:] + LMB[:-1])
                acc = np.zeros(len(lmc))
                for a_, b_ in zip(zs[:-1], zs[1:]):
                    nab = np.array([theory_counts(cosmo, t08, a_, b_, a, b, nz=4, nm=6) for a, b in zip(LMB[:-1], LMB[1:])])
                    acc += nab*Yf(lmc, np.full(len(lmc), 0.5*(a_ + b_)))
                r['dYdlogM'][zk]['t08'] = (acc/(4*np.pi)/np.diff(LMB)).tolist()
            r['bins'][zk] = row
        out[name] = r
        f.write_text(json.dumps(out, default=float))
        print('hmf', name, flush=True)
    return out


def implied_theory_shift(sp, z, lmf):
    """Abundance-matched theory shift: M200c(T08) with the same cumulative density as M_FoF(W13) at redshift z."""
    import pyccl as ccl
    cosmo = ccl_cosmo(sp)
    t08 = ccl.halos.MassFuncTinker08(mass_def=ccl.halos.MassDef200c)
    w13 = ccl.halos.MassFuncWatson13(mass_def=ccl.halos.MassDef('fof', 'matter'))
    lg = np.linspace(12.5, 16.0, 351)
    a = 1/(1 + z)

    def cum(mf):
        n = mf(cosmo, 10**lg, a)
        c = np.cumsum((n[::-1][1:] + n[::-1][:-1])/2*np.diff(lg)[0])[::-1]
        return np.append(c, 0)
    cw, ct = cum(w13), cum(t08)
    out = []
    for m in lmf:
        nw = np.interp(m, lg, cw)
        out.append(np.interp(-nw, -ct, lg) - m)
    return np.array(out)


def main():
    if MODE in ('spectra', 'all'):
        spectra()
    if MODE in ('hmf', 'all'):
        hmf()


if __name__ == '__main__':
    main()
