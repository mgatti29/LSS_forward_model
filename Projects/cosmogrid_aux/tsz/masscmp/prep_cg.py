#!/usr/bin/env python3
"""Mass-definition comparison (2026-12-22), CosmoGrid side: for one CosmoGrid run
  1. z < 1.5 halo lightcone with the campaign functions (cg_tsz_core.build_lightcone: cg_adapter + production
     save_halocatalog, M_FoF > 1e13 Msun, physical Msun), saved as halos.npz (ra, dec, z, M = FoF, M200c_conv =
     production FoF -> M200c interpolator of cg_tsz, own cosmology);
  2. DMO Born convergence at NSIDE 1024 from the run's own compressed_shells (harmonic downgrade as production),
     four DES Y3 source bins (same n(z) file as the painter validation) and a 'highz' source behind the last shell
     (kappa_CMB proxy; y lives at z < 1.5 so the cross-spectrum is set by the shells below that).
usage: prep_cg.py RUN OUTROOT        (RUN = /global/cfs/cdirs/des/cosmogrid/raw/grid/cosmo_XXXXXX/run_K)
Writes OUTROOT/cg/<cosmo>_r<K>/{halos.npz, kappa.npz, info.json}.  Read-only on everything outside OUTROOT.
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
import cg_tsz_core as core                                                       # noqa: E402
import cg_tsz as T                                                               # noqa: E402
import cg_adapter as cga                                                         # noqa: E402

NSIDE = 1024
NZF = '/global/cfs/cdirs/des/www/y3_chains/data_vectors/2pt_NG_final_2ptunblind_02_26_21_wnz_maglim_covupdate_6000HR.fits'


def sp_of(run):
    sp, meta = cga.sims_parameters_from_row(cga.metainfo_row(run))
    return sp, meta


def kappa(run, sp, nproc=64):
    import camb
    import glass
    import healpy as hp
    from astropy.io import fits
    from cosmology import Cosmology
    t0 = time.time()
    counts, t_read = cga.read_counts(run)
    si = cga.load_shell_table(run)
    lo = np.sort(np.asarray(si['lower_z'], float))
    hi = np.sort(np.asarray(si['upper_z'], float))
    dn = cga.downgrade_counts(counts, nside=NSIDE, nproc=nproc)
    del counts
    h = sp['h']
    pars = camb.set_params(H0=100*h, ombh2=sp['Omega_b']*h**2, omch2=sp['Omega_cdm']*h**2, mnu=sp['m_nu'],
                           num_massive_neutrinos=3, w=sp['w0'], wa=sp['wa'], ns=sp['n_s'], As=sp['As'],
                           NonLinear=camb.model.NonLinear_none)
    conv = glass.lensing.MultiPlaneConvergence(Cosmology.from_camb(pars))
    wins = []
    for a, b in zip(lo, hi):
        za = np.linspace(a, b, 100)
        wins.append(glass.shells.RadialWindow(za, np.ones_like(za), 0.5*(a + b)))
    with fits.open(NZF) as f:
        z = np.asarray(f[6].data['Z_MID'], float)
        nz = [np.asarray(f[6].data[f'BIN{i}'], float) for i in range(1, 5)]
    ngal = np.asarray([glass.shells.partition(z, n/np.trapz(n, z), wins) for n in nz])
    res = np.zeros((4, hp.nside2npix(NSIDE)))
    # Born kappa_CMB (z_s = 1100) from all shells: W_i = 3/2 Om (H0/c)^2 int chi (chi_s - chi)/chi_s (1+z) dchi
    import pyccl as ccl
    cc = T.cosmology(sp)[0]
    chi_s = ccl.comoving_radial_distance(cc, 1/1101.)
    wcmb = []
    for a, b in zip(lo, hi):
        zz = np.linspace(a, b, 200)
        ch = ccl.comoving_radial_distance(cc, 1/(1 + zz))
        wcmb.append(1.5*sp['Omega_m']*(h/2997.92458)**2*np.trapz(ch*(chi_s - ch)/chi_s*(1 + zz), ch))
    kcmb = np.zeros(hp.nside2npix(NSIDE))
    for i, w in enumerate(wins):
        c = dn[i]
        delta = c/c.mean() - 1.0 if c.sum() > 0 else np.zeros_like(c)
        kcmb += wcmb[i]*delta
        conv.add_window(delta, w)
        res += ngal[:, i, None]*conv.kappa[None, :]
    return dict(wl=res.astype(np.float32), highz=conv.kappa.astype(np.float32), cmb=kcmb.astype(np.float32), z_last=float(hi.max()),
                n_shells=len(wins), ngal_sum=ngal.sum(1).tolist(), t_read=t_read, t_total=time.time() - t0)


def main():
    run, outroot = Path(sys.argv[1]), Path(sys.argv[2])
    tag = f'{run.parts[-2]}_r{run.name.split("_")[-1]}'
    out = outroot/'cg'/tag
    out.mkdir(parents=True, exist_ok=True)
    sp, meta = sp_of(run)
    info = dict(run=str(run), sims_parameters=sp, cg_meta=meta, nside=NSIDE)
    if not (out/'halos.npz').exists():
        g = core.gen_dir(run, outroot)                       # private 'gen' dir: only cosmogrid_meta.json
        g.mkdir(parents=True, exist_ok=True)
        (g/'cosmogrid_meta.json').write_text(json.dumps(dict(sim_id=core.sim_id_of(run), sims_parameters=sp)))
        tmp = out/'.lc_tmp'
        try:
            pq, lci = core.build_lightcone(run, tmp, root=outroot, zmax=1.5)     # locks under OUTROOT/locks
            H = T.load_halos(pq)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        sel = H['z'] < 1.5
        H = {k: v[sel] for k, v in H.items()}
        _, _, colp = T.cosmology(sp)
        H['M200c_conv'] = T.fof_to_m200c_interpolator(sp, colp, nproc=64)(np.column_stack([np.log10(H['M']), H['z']]))
        np.savez(out/'halos.npz', **H)
        info['lightcone'] = dict(lci, n=int(len(H['z'])), log10_floor=float(np.log10(H['M'].min())))
        print(tag, 'halos', len(H['z']), 'floor', np.log10(H['M'].min()), flush=True)
    kf = out/'kappa.npz'
    if not kf.exists() or 'cmb' not in np.load(kf).files:
        k = kappa(run, sp)
        np.savez(out/'kappa.npz', wl=k.pop('wl'), highz=k.pop('highz'), cmb=k.pop('cmb'))
        info['kappa'] = k
        print(tag, 'kappa', k, flush=True)
    old = json.loads((out/'info.json').read_text()) if (out/'info.json').exists() else {}
    old.update(info)
    (out/'info.json').write_text(json.dumps(old, indent=1, default=float))


if __name__ == '__main__':
    main()
