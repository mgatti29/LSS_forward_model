#!/usr/bin/env python3
"""Validation of CosmoGrid tSZ maps (dev): spectra, expected-range check, reproducibility, variant ratios.

For each map directory (ROOT_MAPS/<rel>[_tag]/y_tsz_2048.npy + tsz_meta.json):
  C_l^yy (pixel window deconvolved), C_l^{y kappa_CMB} with the run's noiseless kappa_cmb_2048_b0.npy, r_l.
  Expected yy: the painter's own GP emulator of C_yy (pinned commit; FLAMINGO cosmology, z < 1.5, M_FoF > 1e13, 11 bins
  l 128-2000, eta folded in as f_gas^2) x halo-model cosmology factor C(cosmo)/C(FLAMINGO) (same cuts) x halo-model
  lightcone factor C(floor, z < 1)/C(1e13, z < 1.5); also divided by (f_b/f_b,FLAMINGO)^2 (the BaryonForge gas
  fraction follows Omega_b/Omega_m, which the GNFW scaling does not).  measured/expected should be O(1) (emulator ~2-10 %, halo-model
  scaling of a GNFW profile applied to the BaryonForge profile: tens of %).
usage: validate_tsz.py OUT.json DIR [DIR ...] [--pairs A:B ...]   (pairs: bitwise / ratio comparisons of two maps)
"""
import json
import sys
from pathlib import Path

import healpy as hp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cg_tsz_core as core                                                        # noqa: E402
import hm_completeness as hm                                                      # noqa: E402
sys.path.insert(0, str(core.PAINTER))

LMAX = 4000
EDGES = np.array([128, 164, 211, 271, 348, 447, 574, 736, 945, 1213, 1558, 2000, 2500, 3000, 4000])
FLAMINGO = dict(H0=68.1, Om=0.306, Ob=0.0486, s8=0.807, ns=0.967, w0=-1.0, m_nu=0.02, box_size_Mpc_over_h=900.,
                n_particles=832**3, path_sim=b'FLAMINGO')


def binned(cl, edges=EDGES):
    ell = np.arange(len(cl))
    return np.array([cl[(ell >= a) & (ell < b)].mean() for a, b in zip(edges[:-1], edges[1:])])


def emulator_cyy(theta):
    """Painter GP emulator: C_yy in its 11 bins at FLAMINGO cosmology (z < 1.5, M_FoF > 1e13)."""
    from cmblensforge.tsz import prior as PR
    from cmblensforge.tsz.painter import load_config
    cfg = load_config(core.PAINTER_CONFIG)
    gp, lo, hi, mu, sd, ref = PR._emulator()
    t = np.atleast_2d([theta[k] for k in core.FREE])
    logyy = gp.predict((t[:, :3] - lo)/(hi - lo))*sd + mu
    corr = (PR._fgas(t[:, 3], cfg)/PR._fgas(cfg['free_parameters']['log10_eta']['fiducial'], cfg))**2
    return np.exp(logyy[0])*corr[0]


def hm_row(sp):
    return dict(H0=sp['h']*100, Om=sp['Omega_m'], O_cdm=sp['Omega_cdm'], Ob=sp['Omega_b'], s8=sp['sigma_8'],
                ns=sp['n_s'], w0=sp['w0'], m_nu=sp['m_nu']/3, box_size_Mpc_over_h=900., n_particles=832**3,
                path_sim=b'x')


def hm_band(res, key, stat, edges):
    cl = np.interp(np.arange(edges[-1] + 1), hm.ELL, np.asarray(res['cl'][key][stat]))
    return binned(cl, edges)


def main():
    out = Path(sys.argv[1])
    dirs = [Path(d) for d in sys.argv[2:] if not d.startswith('--') and ':' not in d]
    pairs = [p.split(':') for p in sys.argv[2:] if ':' in p]
    import pyccl  # noqa: F401  (hm)
    fl = dict(FLAMINGO)
    fl['O_cdm'] = fl['Om'] - fl['Ob'] - 3*0.02/(93.14*(fl['H0']/100)**2)
    hm_fl = hm.one(fl)
    pw = hp.pixwin(core.NSIDE, lmax=LMAX)
    res = {}
    for d in dirs:
        meta = json.loads((d/core.META_NAME).read_text())
        y = np.load(d/core.MAP_NAME).astype(np.float64)
        run = Path(meta['run'])
        k = np.load(core.gen_dir(run)/'kappa_cmb_2048_b0.npy').astype(np.float64)
        ay = hp.map2alm(y, lmax=LMAX, iter=1)
        ak = hp.map2alm(k, lmax=LMAX, iter=1)
        cyy, cyk, ckk = hp.alm2cl(ay)/pw**2, hp.alm2cl(ay, ak)/pw, hp.alm2cl(ak)
        sp = json.loads((core.gen_dir(run)/'cosmogrid_meta.json').read_text())['sims_parameters']
        h = hm.one(hm_row(sp))
        e11 = EDGES[:12]
        cos_fac = hm_band(h, 'm13p0_z1.5', 'yy', e11)/hm_band(hm_fl, 'm13p0_z1.5', 'yy', e11)
        lc_fac = hm_band(h, 'floor_z1.0', 'yy', e11)/hm_band(h, 'm13p0_z1.5', 'yy', e11)
        exp_yy = emulator_cyy(meta['tsz_parameters'])*cos_fac*lc_fac
        b_yy, b_yk, b_kk = binned(cyy), binned(cyk), binned(ckk)
        res[str(d)] = dict(
            sim_id=meta['sim_id'], theta=meta['tsz_parameters'], Om=sp['Omega_m'], s8=sp['sigma_8'], Ob=sp['Omega_b'],
            fb_factor=((sp['Omega_b']/sp['Omega_m'])/(FLAMINGO['Ob']/FLAMINGO['Om']))**2,
            mean_y=meta['map_stats']['mean'], n_halos=meta['halos']['n_painted'],
            log10_floor=meta['halos']['log10_Mfof_min_catalogue'], edges=EDGES.tolist(),
            Cyy=b_yy.tolist(), Cyk=b_yk.tolist(), Ckk=b_kk.tolist(), r_yk=(b_yk/np.sqrt(b_yy*b_kk)).tolist(),
            Dl_yy=(binned(np.arange(LMAX + 1)*(np.arange(LMAX + 1) + 1)*cyy/2/np.pi)).tolist(),
            expected_yy=exp_yy.tolist(), measured_over_expected_yy=(b_yy[:11]/exp_yy).tolist(),
            hm_cosmo_factor=cos_fac.tolist(), hm_lightcone_factor_yy=lc_fac.tolist(),
            hm_lightcone_factor_yk=(hm_band(h, 'floor_z1.0', 'yk', e11)/hm_band(h, 'm13p0_z1.5', 'yk', e11)).tolist())
        r = res[str(d)]
        r['measured_over_expected_yy_fb'] = (np.array(r['measured_over_expected_yy'])/r['fb_factor']).tolist()
        print(f"{d.name}: fb^2 {r['fb_factor']:.2f} meas/exp/fb^2 " + ' '.join(f'{x:.2f}' for x in r['measured_over_expected_yy_fb']) + f" s8 {sp['sigma_8']:.3f} Om {sp['Omega_m']:.3f} <y> {r['mean_y']:.3e} | meas/exp yy "
              + ' '.join(f'{x:.2f}' for x in r['measured_over_expected_yy']) + ' | r_yk '
              + ' '.join(f'{x:.2f}' for x in r['r_yk']), flush=True)
    for a, b in pairs:
        ya, yb = np.load(Path(a)/core.MAP_NAME), np.load(Path(b)/core.MAP_NAME)
        same = bool(np.array_equal(ya.view(np.uint32), yb.view(np.uint32)))
        ra = res.get(a) or res.get(str(Path(a)))
        rb = res.get(b) or res.get(str(Path(b)))
        rec = dict(bitwise_identical=same, max_abs_diff=float(np.max(np.abs(ya.astype(np.float64) - yb))))
        if ra and rb:
            rec['Cyy_ratio_b_over_a'] = (np.array(rb['Cyy'])/np.array(ra['Cyy'])).tolist()
            rec['Cyk_ratio_b_over_a'] = (np.array(rb['Cyk'])/np.array(ra['Cyk'])).tolist()
        res[f'pair|{a}|{b}'] = rec
        print(f'pair {Path(a).name} vs {Path(b).name}: bitwise {same}, ' +
              (' yy ' + ' '.join(f'{x:.3f}' for x in rec.get('Cyy_ratio_b_over_a', [])) +
               ' | yk ' + ' '.join(f'{x:.3f}' for x in rec.get('Cyk_ratio_b_over_a', []))), flush=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
