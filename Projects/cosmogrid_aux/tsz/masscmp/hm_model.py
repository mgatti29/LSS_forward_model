#!/usr/bin/env python3
"""Audit test 1 (2026-12-22): halo-model expectation for each mass choice, with the painter's own harmonic window
u_l(M200c, z) (hm_window.py: includes Y and f_b), 1-halo + 2-halo, Limber, kappa_CMB (z_s = 1100) and DES Y3 WL2 kernels,
z in [0.005, 1.5) as the maps, painted-mass cut M_p >= 10^13.7.

True halos follow X in {Tinker08, Despali16} (200c).  FoF masses are tied to true masses by abundance matching
W13(FoF, b=0.2) -> X per redshift, delta_X(M_F, z).  Mass choices (painted mass M_p; true mass M_t sets bias and matter
profile):
  native : M_p = M_t                     (what native SO would give)
  conv   : M_p = M_F 10^delta_prod       (production FoF->M200c relation, own cosmology)
  fofas  : M_p = M_F
Counts in M_F follow W13 (AM preserves cumulative abundance).  Bias Tinker10 200c; matter profile NFW Duffy08.
usage: hm_model.py OUTROOT"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import analyze as A                                                             # noqa: E402
import cg_tsz as T                                                              # noqa: E402
import pyccl as ccl                                                             # noqa: E402

O = Path(sys.argv[1])
BANDS = [(100, 300), (300, 600), (600, 1000), (1000, 1500), (1500, 2000)]
ELL = np.unique(np.round(np.geomspace(80, 2000, 70)).astype(int))
ZG = np.concatenate([np.geomspace(0.005, 0.1, 14)[:-1], np.linspace(0.1, 1.5, 40)])
LGF = np.arange(12.6, 16.01, 0.02)
MD = ccl.halos.MassDef200c
NZF = A.__dict__.get('NZF', '/global/cfs/cdirs/des/www/y3_chains/data_vectors/'
                     '2pt_NG_final_2ptunblind_02_26_21_wnz_maglim_covupdate_6000HR.fits')
CLIGHT = 299792.458


def mfs():
    return {'T08': ccl.halos.MassFuncTinker08(mass_def=MD), 'D16': ccl.halos.MassFuncDespali16(mass_def=MD),
            'W13': ccl.halos.MassFuncWatson13(mass_def=ccl.halos.MassDef('fof', 'matter'))}


def cum(mf, cosmo, lg, a):
    n = mf(cosmo, 10**lg, a)
    c = np.concatenate([np.cumsum((n[::-1][1:] + n[::-1][:-1])/2*np.diff(lg)[0])[::-1], [0.0]])
    return c


def am_shift(cosmo, X, z, lgF):
    """delta_X(M_F) with n_X(>M_F 10^delta) = n_W13(>M_F) at redshift z."""
    M = mfs()
    lg = np.arange(12.0, 16.6, 0.01)
    cw, cx = cum(M['W13'], cosmo, lg, 1/(1 + z)), cum(M[X], cosmo, lg, 1/(1 + z))
    nw = np.interp(lgF, lg, cw)
    return np.interp(-nw, -cx, lg) - lgF


def prod_shift_grid(sp):
    """production delta on (LGP x ZP) from the package functions (same as the interpolator rows)."""
    from colossus.cosmology import cosmology as cc
    from LSS_forward_model.halos import infer_overdensity_from_fof, fof_to_mdelta
    _, _, colp = T.cosmology(sp)
    name = 'hm%08x' % (abs(hash(json.dumps(colp, sort_keys=True))) % 2**32)
    cc.addCosmology(name, colp); cc.setCosmology(name, persistence='')
    lgp, zp = np.arange(12.6, 16.01, 0.1), np.linspace(0.0, 1.5, 16)
    g = np.zeros((len(lgp), len(zp)))
    for i, m in enumerate(lgp):
        for j, z in enumerate(zp):
            D, c = infer_overdensity_from_fof(10**m, 10**m*sp['h'], z=z, conc_corr_factor=True, cosmo=cc)
            g[i, j] = np.log10(fof_to_mdelta(10**m, D, c, 200, 'crit', Omega_m=sp['Omega_m'], H0=sp['h']*100)/10**m)
    from scipy.interpolate import RegularGridInterpolator
    f = RegularGridInterpolator((lgp, zp), g, bounds_error=False, fill_value=None)
    return lambda lg, z: f(np.column_stack([lg, np.full(len(lg), z)]))


class Window:
    def __init__(self, path):
        from scipy.interpolate import RegularGridInterpolator
        d = np.load(path)
        U = d['U'][:, :, ELL].astype(np.float64)               # (nM, nz, nell)
        Y = d['U'][:, :, 0].astype(np.float64)
        S = U/Y[..., None]
        self.fY = RegularGridInterpolator((d['logM'], d['z']), np.log(Y), bounds_error=False, fill_value=None)
        self.fS = RegularGridInterpolator((d['logM'], d['z']), S, bounds_error=False, fill_value=None)
        self.lo, self.hi = d['logM'][0], d['logM'][-1]

    def __call__(self, lg, z):
        pts = np.column_stack([lg, np.full(len(lg), z)])
        Y = np.exp(self.fY(pts))
        pc = np.column_stack([np.clip(lg, self.lo, self.hi), np.full(len(lg), z)])
        return Y[:, None]*self.fS(pc)                         # (nM, nell)


def kernels(cosmo, sp):
    from astropy.io import fits
    a = 1/(1 + ZG)
    chi = ccl.comoving_radial_distance(cosmo, a)
    H0c = sp['h']*100/CLIGHT
    chis = ccl.comoving_radial_distance(cosmo, 1/1101.)
    Wc = 1.5*sp['Omega_m']*H0c**2*chi*(chis - chi)/chis*(1 + ZG)
    with fits.open(NZF) as f:
        zn = np.asarray(f[6].data['Z_MID'], float); nz = np.asarray(f[6].data['BIN2'], float)
    nz /= np.trapz(nz, zn)
    chin = ccl.comoving_radial_distance(cosmo, 1/(1 + zn))
    Ww = np.array([1.5*sp['Omega_m']*H0c**2*c*(1 + z)*np.trapz(np.where(zn > z, nz*(chin - c)/np.maximum(chin, 1e-9), 0), zn)
                   for c, z in zip(chi, ZG)])
    return chi, Wc, Ww


def model(sp, win, X, choices=('native', 'conv', 'fofas'), prod=None):
    cosmo = A.ccl_cosmo(sp)
    M = mfs()
    b10 = ccl.halos.HaloBiasTinker10(mass_def=MD)
    nfw = ccl.halos.HaloProfileNFW(mass_def=MD, concentration=ccl.halos.ConcentrationDuffy08(mass_def=MD))
    prod = prod or prod_shift_grid(sp)
    chi, Wc, Ww = kernels(cosmo, sp)
    rho = ccl.rho_x(cosmo, 1.0, 'matter')
    out = {c: {k: np.zeros(len(ELL)) for k in ('yy1', 'yy2', 'yc1', 'yc2', 'yw1', 'yw2')} for c in choices}
    dchi = CLIGHT/(sp['h']*100*ccl.h_over_h0(cosmo, 1/(1 + ZG)))
    w = np.gradient(ZG)*dchi                                  # dchi per z node (trapezoid-like)
    for iz, z in enumerate(ZG):
        a = 1/(1 + z)
        k = (ELL + 0.5)/chi[iz]
        pl = ccl.linear_matter_power(cosmo, k, a)
        dX = am_shift(cosmo, X, z, LGF)
        for c in choices:
            if c == 'native':
                lt = LGF; lp = LGF; n = M[X](cosmo, 10**LGF, a)
            else:
                lt = LGF + dX; n = M['W13'](cosmo, 10**LGF, a)
                lp = LGF + (prod(LGF, z) if c == 'conv' else 0.0)
            s = lp >= 13.7
            if not s.any():
                continue
            u = win(lp[s], z)                                  # (nM, nell)
            nn = n[s]*0.02
            bb = b10(cosmo, 10**lt[s], a)
            um = np.array([nfw.fourier(cosmo, kk, 10**lt[s], a)/10**lt[s] for kk in k]).T   # (nM, nell)
            I1 = (nn[:, None]*bb[:, None]*u).sum(0)
            ym = (nn[:, None]*u*(10**lt[s])[:, None]*um).sum(0)/rho
            o = out[c]
            o['yy1'] += w[iz]*chi[iz]**2*(nn[:, None]*u**2).sum(0)
            o['yy2'] += w[iz]*chi[iz]**2*I1**2*pl
            o['yc1'] += w[iz]*Wc[iz]*ym; o['yc2'] += w[iz]*Wc[iz]*I1*pl
            o['yw1'] += w[iz]*Ww[iz]*ym; o['yw2'] += w[iz]*Ww[iz]*I1*pl
    res = {}
    li = np.arange(2001)
    for c, o in out.items():
        for st, (a1, a2) in {'yy': ('yy1', 'yy2'), 'ykcmb': ('yc1', 'yc2'), 'yk2': ('yw1', 'yw2')}.items():
            tot = np.interp(li, ELL, o[a1] + o[a2])
            h2 = np.interp(li, ELL, o[a2])
            res[f'{c}|{st}'] = [float(tot[x:y].mean()) for x, y in BANDS]
            res[f'{c}|{st}|2h_frac'] = [float(h2[x:y].mean()/tot[x:y].mean()) for x, y in BANDS]
    return res


def measured():
    S = dict(np.load(O/'spectra.npz'))
    m = {}
    for cos in ('066206', '047676', '120802'):
        for md in ('conv', 'fofas'):
            for st in ('yy', 'ykcmb', 'yk2'):
                v = [S[k] for k in S if k.startswith(f'CG_cosmo_{cos}_') and k.endswith(f'_{md}_m13.7|{st}')]
                m[f'{cos}|{md}|{st}'] = np.mean(v, 0)
    for n, key in (('flamingo|native', 'F_so_m13.7'), ('flamingo|conv', 'F_conv_m13.7'), ('flamingo|fofas', 'F_fofas_m13.7')):
        for st in ('yy', 'ykcmb', 'yk2'):
            m[f'{n}|{st}'] = S[f'{key}|{st}']
    return m


def main():
    spF = json.loads((O/'ref'/'sp_flamingo.json').read_text())
    sps = {'flamingo': spF}
    for c in ('066206', '047676', '120802'):
        sps[c] = json.loads((O/'cg'/f'cosmo_{c}_r0'/'info.json').read_text())['sims_parameters']
    R = {}
    for c, sp in sps.items():
        win = Window(O/f'win2_{c}.npz')
        prod = prod_shift_grid(sp)
        for X in ('T08', 'D16'):
            R[f'{c}|{X}'] = model(sp, win, X, prod=prod)
            print('model', c, X, flush=True)
    # Omega_m scan of the predicted conversion bias (FLAMINGO window; bias = conv/native is a ratio, Y cancels)
    winF = Window(O/'win2_flamingo.npz')
    scan = {}
    for om in (0.10, 0.15, 0.20, 0.25, 0.306, 0.35, 0.40, 0.45, 0.50):
        sp = dict(spF); fb = spF['Omega_b']/spF['Omega_m']
        sp.update(Omega_m=om, Omega_b=fb*om, Omega_cdm=om - fb*om - spF.get('Omega_nu', 0.0014), sigma_8=0.81)
        prod = prod_shift_grid(sp)
        for X in ('T08', 'D16'):
            r = model(sp, winF, X, choices=('native', 'conv'), prod=prod)
            scan[f'{om}|{X}'] = {st: (np.array(r[f'conv|{st}'])/np.array(r[f'native|{st}'])).tolist() for st in ('yy', 'ykcmb', 'yk2')}
        print('scan', om, flush=True)
    (O/'hm_model.json').write_text(json.dumps(dict(model=R, scan=scan), indent=1))
    report(R, scan)


def report(R, scan):
    m = measured()
    L = ['bands ' + str(BANDS) + '; measured = map spectra (mean over realisations), cut M_painted >= 10^13.7, z < 1.5']
    for st in ('yy', 'ykcmb', 'yk2'):
        L.append(f'== {st}')
        for X in ('T08', 'D16'):
            L.append(f'  -- truth HMF {X}')
            for c in ('flamingo', '066206', '047676', '120802'):
                r = R[f'{c}|{X}']
                for md in ('native', 'conv', 'fofas'):
                    k = f'{c}|{md}|{st}'
                    if k in m:
                        L.append(f'    {c:8s} {md:6s} measured/expected({md}) ' + ' '.join(f'{x:6.3f}' for x in m[k]/np.array(r[f'{md}|{st}'])))
                if f'{c}|conv|{st}' in m:
                    L.append(f'    {c:8s} conv   measured/expected(native)  ' + ' '.join(f'{x:6.3f}' for x in m[f'{c}|conv|{st}']/np.array(r[f'native|{st}']))
                             + '   predicted bias conv/native ' + ' '.join(f'{x:6.3f}' for x in np.array(r[f'conv|{st}'])/np.array(r[f'native|{st}'])))
                L.append(f'    {c:8s} 2-halo fraction (native) ' + ' '.join(f'{x:5.2f}' for x in r[f'native|{st}|2h_frac']))
    L.append('== predicted conversion bias conv/native vs Omega_m (sigma8 0.81, f_b fixed, FLAMINGO window), bands as above')
    for k, v in scan.items():
        L.append(f'  Om {k:10s} yy ' + ' '.join(f'{x:5.3f}' for x in v['yy']) + ' | ykcmb ' + ' '.join(f'{x:5.3f}' for x in v['ykcmb'])
                 + ' | yk2 ' + ' '.join(f'{x:5.3f}' for x in v['yk2']))
    txt = '\n'.join(L)
    (O/'hm_model_summary.txt').write_text(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
