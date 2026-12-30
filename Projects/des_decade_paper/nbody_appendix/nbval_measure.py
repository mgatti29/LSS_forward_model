#!/usr/bin/env python3
"""N-body accuracy appendix: full-sky noiseless tomographic convergence spectra of one simulation, measured with the
production lensing code of LSS_forward_model (release eb03190; checkout = config lfm_path, see README.md).

Production chain reproduced exactly (Projects/des_decade_run/make_mocks.py):
  shells_info -> maps.build_shell_windows_and_partitions(partition_method=PARTITION) (fixed fiducial n(z), no shifts)
  density delta (NSIDE 1024, harmonic downgrade of NSIDE-4096 counts / maps, lmax 2048, pixel-window corrected)
  lensing source: nu_reconstruction.resolve_nu_lensing (TF -> 'omega_m' total matter; CLASS -> 'cb_recnu':
  f_cb delta_cb + f_nu(a) delta_nu^rec, phase-matched linear neutrinos) via maps.NeutrinoLensingSource
  maps.compute_lensing_fields (GLASS multi-plane Born convergence) -> maps.integrate_field(ngal, kappa planes)
No IA, baryons, source clustering, masks, noise or systematics.

Kinds
  gower     PKDGRAV Gower Street run (delta_1024.npy if present, else particles_<step>_4096.parquet, else
            run.<step>.lightcone.npy; a missing shell below ZCUT is an error)
  flagship  Euclid Flagship 2 (FS2 counts_<step>_4096.npy; cold-matter particles, linear nu as in the Flagship run:
            the nu term is added as the linear response f_nu(a) T_nu/T_cb delta_cb from the CLASS file of the Gower runs
            at the Flagship cosmology, exactly the production 'synthetic shell' rule)
  flamingo  FLAMINGO DMO lightcone overdensity shells (TotalMass incl. delta-f neutrinos = total matter source), read
            with Projects/hydro_wl_mocks/hw_adapter (production hydro-mock chain); optional thin z<0.1 layout

Outputs (npz): per sample, the auto and cross spectra of kappa_cb (lensing source delta as stored, i.e. omega_m
normalisation), of kappa_nu (the neutrino term alone) and their cross, so that every prescription is a linear
combination: omega_m: C_cb; cb: f_cb^2 C_cb; cb_recnu: f_cb^2 C_cb + 2 f_cb C_cbnu + C_nu.  Also the Born coefficient
matrix A (bins x shells: kappa_bin = sum_j A_bj delta_j, from GLASS on a unit basis), the shell edges and provenance.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import healpy as hp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nbval_config as C                       # noqa: E402  (locations: config/<site>.json)
from nbval_conventions import (NSIDE, LMAX, ZCUT, PARTITION, NU_LENSING, NU_GRID, NU_NSIDE, NU_DR,  # noqa: E402
                               GOWER_DENSITY, measure_conventions, measure_sha)
import nbval_nz                                # noqa: E402

CFG = None
REL = None
# Euclid Flagship 2 (Castander+24 s2.1); neutrinos Omega_nu 0.00140343 (minimal normal hierarchy)
FS2_COSMO = dict(Omega_m=0.319, Omega_b=0.049, h=0.67, As=2.1e-9, n_s=0.96, w0=-1.0, wa=0.0)


def init(config=None):
    global CFG, REL
    CFG = C.load(config)
    REL = C.setup_paths(CFG)
    return CFG


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def nz_samples(samples):
    return nbval_nz.load(CFG, samples)


# ----------------------------------------------------------------------------------------------------- density
_P = {}


def _down4096(i):
    """Production chain (maps.make_density_maps): counts -> delta at native NSIDE -> map2alm(lmax 2 NSIDE) / native
    pixwin -> alm2map(NSIDE, pixwin=True)."""
    src = _P['files'][i]
    if src.endswith('.parquet'):
        import pandas as pd
        counts = np.asarray(pd.read_parquet(src)).ravel().astype(np.float64)
    else:
        counts = np.load(src).astype(np.float64)
    st = dict(file=src, total=float(counts.sum()), neg=int((counts < 0).sum()))
    if counts.sum() == 0:
        return i, np.zeros(hp.nside2npix(NSIDE), np.float32), dict(st, empty=True)
    nin = hp.npix2nside(counts.size)
    d = counts/counts.mean() - 1.0
    alm = hp.map2alm(d, lmax=LMAX)
    alm = hp.almxfl(alm, 1.0/hp.sphtfunc.pixwin(nin)[:LMAX + 1])
    m = hp.alm2map(alm, nside=NSIDE, pixwin=True)
    return i, m.astype(np.float32), st


def downgrade_files(files, nproc):
    from LSS_forward_model.maps import fork_pool
    _P.clear(); _P['files'] = files
    out = np.empty((len(files), hp.nside2npix(NSIDE)), np.float32)
    stats = [None]*len(files)
    pool = fork_pool(max(1, min(nproc, len(files))))
    try:
        for i, m, s in pool.imap_unordered(_down4096, range(len(files))):
            out[i], stats[i] = m, s
    finally:
        pool.terminate()
    return out, stats


# ----------------------------------------------------------------------------------------------------- per kind
def setup_gower(sim, nproc):
    from LSS_forward_model.cosmology import read_sims_params, recover_shell_info
    from LSS_forward_model.nu_reconstruction import resolve_nu_lensing
    sim = Path(sim)
    sp, cb = read_sims_params(str(sim) + '/')
    info = recover_shell_info(str(sim/'z_values.txt'), max_z=49)
    nu_mode, nu_res = resolve_nu_lensing(sim, NU_LENSING)
    steps_far_to_near = np.asarray(info['Step']).astype(int)
    keep = np.asarray(info['z_near']) < ZCUT
    info = {k: np.asarray(v)[keep] if np.ndim(v) and len(v) == len(keep) else v for k, v in info.items()}
    steps_near_to_far = np.asarray(info['Step']).astype(int)[::-1]
    dpath = sim/GOWER_DENSITY[0]
    t0 = time.time()
    if dpath.exists():
        full = np.load(dpath, mmap_mode='r')
        nall = full.shape[0]
        # delta_1024 rows are low -> high z over ALL shells of recover_shell_info (production make_density_maps)
        idx_all = list(np.asarray(steps_far_to_near)[::-1])
        rows = [idx_all.index(s) for s in steps_near_to_far]
        assert nall >= len(idx_all), (nall, len(idx_all))
        density = np.asarray(full[rows], dtype=np.float32)
        dens_src = dict(file=str(dpath), rows=rows, n_rows=int(nall))
    else:
        # production make_density_maps order: particles_<step>_4096.parquet, else run.<step>.lightcone.npy
        files, missing = [], []
        for s in steps_near_to_far:
            cand = [sim/pat.format(step=int(s)) for pat in GOWER_DENSITY[1:]]
            hit = [str(f) for f in cand if f.exists()]
            files.append(hit[0] if hit else None)
            if not hit:
                missing.append(int(s))
        if missing:     # production would substitute synthetic shells: not acceptable for a validation measurement
            raise SystemExit(f'{sim}: no density file for steps {missing} (z_near < {ZCUT}); tried {GOWER_DENSITY[1:]}')
        density, stats = downgrade_files(files, nproc)
        dens_src = dict(files=sorted({Path(f).name.split('_')[0].split('.')[0] for f in files}), missing=[],
                        pattern=[Path(f).name for f in files[:1]])
    log(f'density {density.shape} in {time.time() - t0:.0f} s; nu lensing {nu_mode} ({nu_res["reason"]})')
    return dict(kind='gower', sim=str(sim), sp={k: (float(v) if np.isscalar(v) and not isinstance(v, str) else v)
                                                 for k, v in sp.items()},
                camb=cb['pars_camb'], info=info, density=density, steps=steps_near_to_far, nu_mode=nu_mode,
                nu_resolution=nu_res, density_source=dens_src)


def setup_flagship(nproc):
    import camb
    from LSS_forward_model.cosmology import make_cosmo_bundle
    FS2 = Path(C.need(CFG, 'fs2_dir'))
    rows = [l.split() for l in (FS2/'steps.fs2.ssv').read_text().splitlines()[1:]]
    step = np.array([int(r[0]) for r in rows]); dmin = np.array([float(r[1]) for r in rows])
    dmax = np.array([float(r[2]) for r in rows])                     # Mpc/h
    c = FS2_COSMO
    # neutrinos of the Flagship run: Omega_nu 0.00140343 (minimal normal hierarchy) -> as the Gower V14_014 CLASS file
    o_nu = 0.00140343
    sp = dict(Omega_m=c['Omega_m'], Omega_b=c['Omega_b'], Omega_nu=o_nu, Omega_cdm=c['Omega_m'] - c['Omega_b'] - o_nu,
              h=c['h'], As=c['As'], n_s=c['n_s'], w0=-1.0, wa=0.0, m_nu=o_nu*93.14*c['h']**2, n_nu=3,
              sigma_8=0.813, Omega_r=2.47e-5/c['h']**2)
    cb = make_cosmo_bundle(sp)
    pars = cb['pars_camb']
    res = camb.get_background(pars)
    zg = np.linspace(0, 12, 120001)
    chi = res.comoving_radial_distance(zg)*c['h']                    # Mpc/h
    zlo, zhi = np.interp(dmin, chi, zg), np.interp(dmax, chi, zg)
    order = np.argsort(-zhi)                                         # far -> near, as recover_shell_info
    info = dict(Step=step[order].astype(float), z_far=zhi[order], z_near=zlo[order], delta_z=(zhi - zlo)[order],
                cmd_far=dmax[order], cmd_near=dmin[order], delta_cmd=(dmax - dmin)[order])
    keep = info['z_near'] < ZCUT
    info = {k: v[keep] for k, v in info.items()}
    steps_near_to_far = info['Step'].astype(int)[::-1]
    files = [str(FS2/f'counts_{s}_4096.npy') for s in steps_near_to_far]
    t0 = time.time()
    density, stats = downgrade_files(files, nproc)
    log(f'Flagship density {density.shape} in {time.time() - t0:.0f} s')
    return dict(kind='flagship', sim=str(FS2), sp=sp, camb=pars, info=info, density=density, steps=steps_near_to_far,
                nu_mode='cb_linresp', nu_resolution=dict(reason='Flagship 2: cold-matter particles, linear nu (Castander+24)'),
                density_source=dict(files='counts_<step>_4096.npy', neg_pixels=int(sum(s.get('neg', 0) for s in stats))))


def setup_flamingo(run, box, lc, layout, nproc, file_chain=False):
    os.environ.setdefault('LFM_PRODUCTION', str(REL))
    sys.path.insert(0, C.need(CFG, 'hw_dir'))
    import hw_adapter as hw
    from LSS_forward_model.cosmology import make_cosmo_bundle
    sp = hw.sims_parameters('L1_m9_DMO' if run.endswith('_DMO') else run)   # D3A cosmology (same for all DMO runs)
    cb = make_cosmo_bundle(sp)
    path = hw.shell_file(box, run, nside=2048, lc=lc)
    info, names = hw.shells_info_from_file(path, sp)
    t0 = time.time()
    # density chain as hw_v2/v3: native NSIDE-4096 TotalMass maps when complete (same chain as Gower production),
    # else the overdensity_nside2048 files (band-limited resampling; <=0.3% at l 1500-2000, audit/transfer_*.json)
    idx_all = [int(n.split('_')[1]) for n in names]
    native = (not file_chain) and len(hw.native_available(box, run, nshell=len(names), lc=lc)) == 0
    chain = 'native4096' if native else 'overdensity2048'

    def read(sel):
        if native:
            return hw.read_density_native(box, run, [idx_all[i] for i in sel], nside=NSIDE, nproc=nproc, lc=lc)[0]
        return hw.read_density(path, [names[i] for i in sel], nside=NSIDE, nproc=nproc)[0]
    nz_near = np.asarray(info['z_near'])[::-1]                         # low -> high z, thick layout
    sel = [i for i in range(len(names)) if nz_near[i] < ZCUT]
    if layout == 'thin_lowz_v1':
        thin = hw.thin_products(box, run, lc=lc)
        if thin is None:
            raise SystemExit(f'no thin products for {box}/{run}/lc{lc}')
        info, _ = hw.shells_info_thin(info, names, thin, sp)
        d_thin, st_thin, _ = hw.read_density_thin(thin, nside=NSIDE, nproc=10)
        assert all(s['chain'] == chain for s in st_thin), ('thin/thick chain mismatch', chain, st_thin[0]['chain'])
        density = np.concatenate([d_thin, read([i for i in sel if i >= 2])])
    else:
        density = read(sel)
    keep_n = len(density)
    assert keep_n == int(np.sum(np.asarray(info['z_near']) < ZCUT))
    info = {k: (np.asarray(v)[-keep_n:] if np.ndim(v) and len(v) == len(info['Step']) else v) for k, v in info.items()}
    steps = np.asarray(info['Step']).astype(int)[::-1]
    log(f'FLAMINGO {run} lc{lc} {layout}: density {density.shape} in {time.time() - t0:.0f} s')
    return dict(kind='flamingo', sim=str(path), sp=sp, camb=cb['pars_camb'], info=info, density=density, steps=steps,
                nu_mode='omega_m', nu_resolution=dict(reason='FLAMINGO TotalMass: total matter incl. delta-f neutrinos'),
                density_source=dict(file=str(path), layout=layout, chain=chain))


# ----------------------------------------------------------------------------------------------------- nu term
def nu_maps(S, shells):
    """Neutrino term of the lensing source per shell (low -> high z), or None.  cb_recnu: production
    NeutrinoLensingSource(...)(i, delta) - f_cb delta (exactly the added term); flagship: linear response."""
    from LSS_forward_model.maps import NeutrinoLensingSource
    if S['nu_mode'] == 'cb_recnu':
        n = len(shells)
        src = NeutrinoLensingSource(S['camb'], shells, mode='cb_recnu', nside=NSIDE, sim=S['sim'],
                                    shell_steps=[int(s) for s in S['steps']], nu_shells=list(range(n)), nu_synthetic=[],
                                    nu_grid=NU_GRID, nu_nside=NU_NSIDE, nu_dr=NU_DR)
        out = np.empty_like(S['density'])
        for i in range(n):
            d = np.asarray(S['density'][i], np.float64)
            out[i] = (src(i, d) - src.f_cb*d).astype(np.float32)
        meta = dict(src.meta, f_cb=src.f_cb)
        if int(meta.get('seed', -1)) == 0:
            # RngStream rejects an all-zero key ("First 3 seeds = 0"): each OpenMP stream keeps its creation state, so the
            # reconstructed nu phases are neither PKDGRAV's nor reproducible.  Amplitude effect on C_l <= 2e-4 for the
            # 0.06 eV derivative runs (der_dom_m run000 measured twice, 2026-12-29); flagged, not corrected.
            meta['nu_phase_warning'] = 'iSeed 0: nu phases non-deterministic (RngStream all-zero key)'
            log('WARNING:', meta['nu_phase_warning'])
        return out, meta
    if S['nu_mode'] == 'cb_linresp':                     # Flagship: production synthetic-shell rule, all shells
        from LSS_forward_model.nu_reconstruction import ClassFile
        FS2_CLASS = C.need(CFG, 'fs2_class')
        cls = ClassFile(str(FS2_CLASS), 1., 1.)
        h2 = (S['camb'].H0/100.)**2
        om = float(S['camb'].omegam)
        rho_m0 = om*cls.rho_of_a('crit', 1.0)
        ell = np.arange(LMAX + 1)
        out = np.empty_like(S['density'])
        for i, w in enumerate(shells):
            a = 1./(1. + float(w.zeff))
            k = (ell + 0.5)/(cls.chi_of_a(a)*cls.h)
            resp = cls.rho_of_a('ncdm', a)*a**3/rho_m0*cls.nu_over_cb(a, k)
            alm = hp.map2alm(np.asarray(S['density'][i], np.float64), lmax=LMAX, iter=0)
            out[i] = hp.alm2map(hp.almxfl(alm, resp), NSIDE, lmax=LMAX).astype(np.float32)
        f_cb = 1. - float(S['camb'].omnuh2)/h2/om
        return out, dict(mode='cb_linresp', f_cb=f_cb, class_file=str(FS2_CLASS))
    return None, dict(mode=S['nu_mode'], f_cb=1.0)


def gower_nbar_local(sim):
    """(nGrid/dBoxSize)^3 [(h/Mpc)^3] from the run's control.par."""
    import re
    cp = (Path(sim)/'control.par').read_text()
    ng = float(re.search(r'^\s*nGrid\s*=\s*([0-9.eE+]+)', cp, re.M).group(1))
    L = float(re.search(r'^\s*dBoxSize\s*=\s*([0-9.eE+]+)', cp, re.M).group(1))
    return (ng/L)**3


# ----------------------------------------------------------------------------------------------------- main
def measure(S, samples, nproc):
    from LSS_forward_model.maps import build_shell_windows_and_partitions, compute_lensing_fields, integrate_field
    nzs, nzprov = nz_samples(samples)
    prov = C.provenance(CFG)
    out = dict(meta=dict(kind=S['kind'], sim=S['sim'], nu_mode=S['nu_mode'], nu_resolution=S['nu_resolution'],
                         density_source=S['density_source'], lfm_release=prov['lfm_commit'], lfm_path=str(REL),
                         provenance=prov, nz=nzprov, conventions=measure_conventions(), conventions_sha=measure_sha(),
                         nside=NSIDE, lmax=LMAX, zcut=ZCUT, partition=PARTITION,
                         sp={k: v for k, v in S['sp'].items() if isinstance(v, (int, float, str))}))
    if S['kind'] == 'gower':              # theory inputs travel with the output (comparison at another site)
        import nbval_theory as T
        out['meta']['theory_cosmo'] = T.cosmo_from_sim(S['sim'])
        out['meta']['nbar'] = gower_nbar_local(S['sim'])
    t0 = time.time()
    shells, steps, zeff, _ = build_shell_windows_and_partitions(S['info'], nzs[samples[0]][0], nzs[samples[0]][1],
                                                                partition_method=PARTITION)
    assert len(shells) == len(S['density']), (len(shells), S['density'].shape)
    assert np.all(np.asarray(steps) == np.asarray(S['steps'])), 'shell order mismatch'
    numaps, numeta = nu_maps(S, shells)
    out['meta']['nu'] = {k: v for k, v in numeta.items() if isinstance(v, (int, float, str, list, dict))}
    log(f'nu term: {numeta.get("mode")} f_cb {numeta.get("f_cb")} ({time.time() - t0:.0f} s)')
    planes = compute_lensing_fields(S['density'], shells, S['camb'], NSIDE, do_kappa=True, do_shear=False)['kappa']
    planes_nu = None
    if numaps is not None:
        planes_nu = compute_lensing_fields(numaps, shells, S['camb'], NSIDE, do_kappa=True, do_shear=False)['kappa']
    unit = compute_lensing_fields(np.eye(len(shells)), shells, S['camb'], NSIDE, do_kappa=True, do_shear=False)['kappa']
    log(f'GLASS Born planes ({time.time() - t0:.0f} s)')
    for s in samples:
        z, nz = nzs[s]
        _, _, _, ngal = build_shell_windows_and_partitions(S['info'], z, nz, partition_method=PARTITION)
        kb = integrate_field(ngal, planes)
        alm_cb = [hp.map2alm(m, lmax=LMAX) for m in kb]
        res = dict(ngal=ngal, A=ngal @ unit, kappa_mean=kb.mean(1))
        nb = len(kb)
        res['cl_cb'] = np.array([[hp.alm2cl(alm_cb[i], alm_cb[j]) for j in range(nb)] for i in range(nb)])
        if planes_nu is not None:
            kn = integrate_field(ngal, planes_nu)
            alm_nu = [hp.map2alm(m, lmax=LMAX) for m in kn]
            res['cl_nu'] = np.array([[hp.alm2cl(alm_nu[i], alm_nu[j]) for j in range(nb)] for i in range(nb)])
            res['cl_cbnu'] = np.array([[hp.alm2cl(alm_cb[i], alm_nu[j]) for j in range(nb)] for i in range(nb)])
        out[s] = res
        log(f'{s}: spectra done ({time.time() - t0:.0f} s)')
    out['meta']['zeff'] = np.asarray(zeff).tolist()
    out['meta']['steps'] = [int(x) for x in steps]
    out['meta']['z_near'] = np.asarray(S['info']['z_near'])[::-1].tolist()
    out['meta']['z_far'] = np.asarray(S['info']['z_far'])[::-1].tolist()
    out['meta']['wall_s'] = time.time() - t0
    return out


def save(out, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = {'meta': json.dumps(out['meta'], default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))}
    for s, r in out.items():
        if s == 'meta':
            continue
        for k, v in r.items():
            flat[f'{s}__{k}'] = np.asarray(v)
    tmp = path.with_suffix('.tmp.npz')
    np.savez(tmp, **flat)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['gower', 'flagship', 'flamingo'])
    ap.add_argument('--sim', default=None, help='gower: simulation directory')
    ap.add_argument('--run', default='L1_m9_DMO'); ap.add_argument('--box', default='L1000N1800')
    ap.add_argument('--lc', type=int, default=0)
    ap.add_argument('--layout', default='native_thick', choices=['native_thick', 'thin_lowz_v1'])
    ap.add_argument('--samples', nargs='+', default=['DESY6', 'NGC'])
    ap.add_argument('--config', default=None, help='site config (default $NBVAL_CONFIG or config/nersc.json)')
    ap.add_argument('--nproc', type=int, default=32)
    ap.add_argument('--file-chain', action='store_true', help='flamingo: force the overdensity_nside2048 chain')
    ap.add_argument('--out', required=True, help='output npz (relative paths: relative to the config workdir)')
    a = ap.parse_args()
    init(a.config)
    if not Path(a.out).is_absolute():                 # relative outputs are relative to the site workdir
        a.out = str(Path(C.need(CFG, 'workdir'))/a.out)
    if Path(a.out).exists():
        log('exists, skipping', a.out); return
    if a.kind == 'gower':
        S = setup_gower(a.sim, a.nproc)
    elif a.kind == 'flagship':
        S = setup_flagship(a.nproc)
    else:
        S = setup_flamingo(a.run, a.box, a.lc, a.layout, a.nproc, a.file_chain)
    out = measure(S, a.samples, a.nproc)
    save(out, a.out)
    log('saved', a.out)


if __name__ == '__main__':
    main()
