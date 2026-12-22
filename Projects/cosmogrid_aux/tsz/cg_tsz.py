#!/usr/bin/env python3
"""CosmoGrid tSZ stage (cg_tsz_v1): one full-sky noiseless Compton-y map (NSIDE 2048, float32, RING) per cosmology,
painted on the campaign's existing halo lightcone with the CMBLensForge independent pressure painter (wrapped, not
modified: branch tsz-pressure-painter, commit 8185462, model tsz_independent_v1).

Inputs (read only, written by the frozen generation stage): ROOT/mocks/<rel>/halo_lightcone_bary.parquet (FoF halos,
log10 M_FoF/Msun x 1000, observed z x 1e4, ra/dec deg in the frame of delta_b / kappa_CMB; M_FoF > max(1e13, 151 m_p),
z < 1) and ROOT/mocks/<rel>/cosmogrid_meta.json (sims_parameters).  Nothing of the generation tree is modified.
Per cosmology:
  1. theta = 4 tSZ parameters drawn uniformly (no rejection) from the approved prior with
     seed = stable_seed(sim_id, 'tsz_pressure', 'tsz_independent_v1', 0)  (matter draw: stable_seed(sim_id, 'baryons', 0))
  2. halos: TSZ_LC_ZMAX = 1.5 (default): lightcone rebuilt to z < 1.5 in <out>/.lc_tmp from pkd_halos.tar.gz with
     cg_adapter + production save_halocatalog (read-only imports; tar read inside the campaign-wide CFS semaphore,
     ROOT/locks/cfs_read, 24 slots shared with generation), its z < 1 rows required bit-identical (sorted sha256) to the
     campaign file, scratch deleted after loading; TSZ_LC_ZMAX = 1.0: campaign file.  Painter selection M_FoF > 1e13, z < 1.5
  3. FoF -> M200c: the painter's conversion (LSS_forward_model.halos.build_fof_to_m200c_interpolator: More+11 b = 0.2,
     Ishiyama21 c200c x (0.6 z + 0.8), NFW, grid log M 12-15.5 x z 0-1.5, 200 x 200, linear extrapolation) in the run's
     own cosmology, with the concentration evaluated at M h (the 2026-12-06 unit fix of the validated chain; the
     frozen production package 40fb658 predates it, so the grid is rebuilt here, in parallel, from its unchanged
     infer_overdensity_from_fof / fof_to_mdelta)
  4. painter.paint (BaryonForge Gas + DarkMatterBaryon -> Pressure x (1 - f_nt) -> ThermalSZ, HealPixel(2048) window,
     z table to 1.51) with NJOBS = 128 fixed splits (bit-reproducible)
  5. ROOT/tsz_maps/<rel>/y_tsz_2048.npy (tmp + os.replace) and tsz_meta.json (theta, seed, provenance, timings, stats)
  6. content verification (cg_tsz_verify.py); only then queue DONE (ROOT/queue/tsz/done/<key>.json)

usage:
  cg_tsz.py paint RUN [RUN ...] [--out-root DIR] [--log10-mfof-min X] [--tag T] [--nproc N]      (dev, no queue)
  cg_tsz.py queue --manifest M --deadline EPOCH --stream S [--root ROOT] [--nproc N]           (production)
"""
import argparse
import gc
import json
import os
import resource
import shutil
import socket
import sys
import time
import traceback
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cg_tsz_core as core                                                        # noqa: E402
import cg_tsz_verify as verify                                                    # noqa: E402
sys.path.insert(0, str(HERE.parent/'production'))
import cg_queue                                                                   # noqa: E402  (read-only import)
sys.path.insert(0, str(core.PAINTER))
sys.path.insert(0, str(core.LFM))


def log(msg):
    print(f"{time.strftime('%F %T')} [{socket.gethostname()}:{os.getpid()}] {msg}", flush=True)


def rss_gb():
    return dict(self_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                children_GB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/2**20)


# ------------------------------------------------------------------------------------------------------------------
# cosmology and FoF -> M200c
# ------------------------------------------------------------------------------------------------------------------

def cosmology(sp):
    """painter.cosmology_from_sim from a sims_parameters dict (CosmoGrid runs have no CLASS/control.par files)."""
    import pyccl as ccl
    cosmo_ccl = ccl.Cosmology(Omega_c=sp['Omega_cdm'], Omega_b=sp['Omega_b'], h=sp['h'], sigma8=sp['sigma_8'],
                              n_s=sp['n_s'], w0=sp['w0'], wa=sp['wa'], m_nu=[sp['m_nu']/3.0]*3,
                              mass_split='equal', matter_power_spectrum='linear')
    cdict = {'Omega_m': sp['Omega_m'], 'sigma8': sp['sigma_8'], 'h': sp['h'], 'n_s': sp['n_s'],
             'w0': sp['w0'], 'wa': sp['wa'], 'Omega_b': sp['Omega_b']}
    colp = {'flat': True, 'H0': sp['h']*100.0, 'Om0': sp['Omega_m'], 'Ob0': sp['Omega_b'], 'sigma8': sp['sigma_8'],
            'ns': sp['n_s'], 'w0': sp['w0'], 'wa': sp['wa']}          # = cosmology.make_cosmo_bundle colossus_params
    return cosmo_ccl, cdict, colp


_G = {}


def _grid_row(i):
    from LSS_forward_model.halos import infer_overdensity_from_fof, fof_to_mdelta
    sp, cc, lg, zg = _G['sp'], _G['cc'], _G['lg'], _G['zg']
    h = float(sp['h'])
    M_ = 10.0**lg[i]
    row = np.empty(len(zg))
    for j, z_ in enumerate(zg):
        Delta_fof, c_fof = infer_overdensity_from_fof(M_, M_*h, z=z_, conc_corr_factor=True, cosmo=cc)
        row[j] = fof_to_mdelta(M_, Delta_fof, c_fof, Delta_target=200, ref_density='crit',
                               Omega_m=sp['Omega_m'], H0=sp['h']*100.0)
    return i, row


def fof_to_m200c_interpolator(sp, colp, nproc=64, logM_grid=(12.0, 15.5, 200), z_grid=(0.0, 1.5, 200)):
    """Exactly halos.build_fof_to_m200c_interpolator of the validated (h-fixed) chain, rows computed in parallel."""
    from colossus.cosmology import cosmology as cc
    from colossus.halo import concentration
    from scipy.interpolate import RegularGridInterpolator
    cc.addCosmology('cg_tsz', colp)
    cc.setCosmology('cg_tsz', persistence='')          # no colossus cache files (home quota, many nodes)
    concentration.concentration(1e14, '200c', 0.5, model='ishiyama21')    # warm sigma(R) tables before forking
    lg = np.linspace(*logM_grid[:2], logM_grid[2])
    zg = np.linspace(*z_grid[:2], z_grid[2])
    _G.update(sp=sp, cc=cc, lg=lg, zg=zg)
    grid = np.empty((len(lg), len(zg)))
    if nproc > 1:
        with get_context('fork').Pool(nproc) as pool:
            for i, row in pool.imap_unordered(_grid_row, range(len(lg))):
                grid[i] = row
    else:
        for i in range(len(lg)):
            grid[i] = _grid_row(i)[1]
    _G.clear()
    return RegularGridInterpolator((lg, zg), grid, bounds_error=False, fill_value=None)


# ------------------------------------------------------------------------------------------------------------------
# halos
# ------------------------------------------------------------------------------------------------------------------

def load_halos(parquet):
    """ra, dec [deg], z (observed), M (FoF, physical Msun) from the campaign halo lightcone (production encoding)."""
    import pyarrow.parquet as pq
    from LSS_forward_model.halos import recover_halo_mass, recover_halo_redshift
    t = pq.read_table(parquet, columns=['log_M', 'redshift', 'ra_deg', 'dec_deg']).to_pandas()
    M = recover_halo_mass(t, preferred_mass_col='log_M')         # 10**(log_M/1000), Msun (no h)
    z = recover_halo_redshift(t)                                 # redshift/1e4
    return dict(ra=t['ra_deg'].to_numpy(np.float64), dec=t['dec_deg'].to_numpy(np.float64),
                z=np.asarray(z, np.float64), M=np.asarray(M, np.float64))


# ------------------------------------------------------------------------------------------------------------------
# one cosmology
# ------------------------------------------------------------------------------------------------------------------

HM_BANDS = [(100, 300), (300, 1000), (1000, 2000), (2000, 4000)]


def hm_completeness_factors(sp, lc_zmax):
    """Per-cosmology halo-model completeness factors (hm_completeness.one: Tinker08/Tinker10 200c, Arnaud GNFW, NFW,
    CAMB linear; FoF -> M200c shift -0.095 dex; floor = 151 m_p), band ratios of l^2-weighted C_l, for yy and y x kappa_CMB:
      floor_vs_1e13         C(M_FoF > max(floor, 1e13), z < lc_zmax) / C(M_FoF > 1e13, z < lc_zmax)
      zcut_vs_1p5           C(M_FoF > 1e13, z < lc_zmax) / C(M_FoF > 1e13, z < 1.5)      (1 when lc_zmax = 1.5)
      lightcone_vs_painter  C(M_FoF > floor, z < lc_zmax) / C(M_FoF > 1e13, z < 1.5)     (product of the two)
      painter_vs_all_z3     C(M_FoF > 1e13, z < 1.5) / C(M_FoF > 1e12, z < 3)            (context: outside the painter)
    Validated against painted maps on the pilots to 1-5 % in these ratios (report 2026-12-21)."""
    import hm_completeness as hm
    row = dict(H0=sp['h']*100, Om=sp['Omega_m'], O_cdm=sp['Omega_cdm'], Ob=sp['Omega_b'], s8=sp['sigma_8'],
               ns=sp['n_s'], w0=sp['w0'], m_nu=sp['m_nu']/3, box_size_Mpc_over_h=900., n_particles=832**3,
               path_sim=b'x')
    r = hm.one(row)

    def f(a, b, stat):
        return {f'{lo}-{hi}': hm.band(r['cl'][a][stat], lo, hi)/hm.band(r['cl'][b][stat], lo, hi) for lo, hi in HM_BANDS}
    z = f'z{lc_zmax}'
    fl = 'floor' if r['log10_floor_fof'] > core.LC_MASS_LIMIT else 'm13p0'    # effective cut max(151 m_p, 1e13)
    out = {'model': 'hm_completeness.one (GNFW Arnaud10, Tinker08 200c, FoF->M200c -0.095 dex)',
           'log10_floor_fof_151mp': r['log10_floor_fof']}
    for stat in ('yy', 'yk'):
        out[stat] = dict(floor_vs_1e13=f(f'{fl}_{z}', f'm13p0_{z}', stat), zcut_vs_1p5=f(f'm13p0_{z}', 'm13p0_z1.5', stat),
                         lightcone_vs_painter=f(f'{fl}_{z}', 'm13p0_z1.5', stat),
                         painter_vs_all_z3=f('m13p0_z1.5', 'm12p0_z3.0', stat))
    return out


def paint_run(run, out_dir, nproc=64, njobs=core.NJOBS, nside=core.NSIDE, mmin=None, mmax=None, theta=None,
              gen_root=core.ROOT):
    """Paint one cosmology into out_dir (map + meta, atomic).  mmin/mmax/theta overrides are for dev tests only."""
    from cmblensforge.tsz import painter as P
    import BaryonForge
    timings, t0 = {}, time.time()
    prov = core.painter_provenance()
    cfg = P.load_config(core.PAINTER_CONFIG)
    gdir = core.gen_dir(run, gen_root)
    sim_id = core.sim_id_of(run)
    meta_cg = json.loads((gdir/'cosmogrid_meta.json').read_text())
    if meta_cg['sim_id'] != sim_id:
        raise RuntimeError(f'{gdir}: sim_id {meta_cg["sim_id"]} != {sim_id}')
    sp = meta_cg['sims_parameters']
    th_draw, seed = core.draw_theta(sim_id)
    th = th_draw if theta is None else dict(zip(core.FREE, theta))
    tvec = [th[k] for k in core.FREE]
    if not P.in_prior(tvec, cfg):
        raise RuntimeError(f'theta {th} outside the painter prior')
    camp = gdir/'halo_lightcone_bary.parquet'
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir/core.LC_TMP                     # per-claim scratch; removed below, and by the claim wipe
    lc = dict(z_max=core.LC_ZMAX, mass_limit_log10=core.LC_MASS_LIMIT, campaign_parquet=str(camp),
              campaign_parquet_bytes=camp.stat().st_size)
    try:
        if core.LC_ZMAX > 1.0:
            t = time.time()
            parquet, info = core.build_lightcone(run, tmp, root=gen_root, zmax=core.LC_ZMAX)
            timings['build_lightcone'] = time.time() - t
            t = time.time()
            sha_new, n_new = core.rows_sha256(parquet, 1.0)
            sha_camp, n_camp = core.rows_sha256(camp, 1.0)
            timings['check_z_lt_1_rows'] = time.time() - t
            lc.update(source='rebuilt from pkd_halos.tar.gz (cg_adapter + production save_halocatalog)', **info,
                      sha256_z_lt_1_rows=sha_new, n_rows_z_lt_1=n_new, campaign_sha256_z_lt_1_rows=sha_camp,
                      campaign_n_rows=n_camp, z_lt_1_identical=bool(sha_new == sha_camp and n_new == n_camp))
            if not lc['z_lt_1_identical']:
                raise RuntimeError(f'rebuilt lightcone z<1 rows differ from the campaign file ({n_new} vs {n_camp})')
        else:
            parquet = camp
            sha, n = core.rows_sha256(camp, 1.0)
            lc.update(source='campaign halo_lightcone_bary.parquet', sha256_z_lt_1_rows=sha, n_rows_z_lt_1=n)
        t = time.time()
        halos = load_halos(parquet)
        timings['load_halos'] = time.time() - t
        lc['n_rows'] = int(len(halos['z']))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    lmin = cfg['halos']['log10_M_fof_min'] if mmin is None else mmin
    zmax = cfg['halos']['z_max']
    sel = (halos['z'] < zmax) & (halos['M'] > 10**lmin)
    if mmax is not None:
        sel &= halos['M'] <= 10**mmax
    ra, dec, z, Mf = (halos[k][sel] for k in ('ra', 'dec', 'z', 'M'))
    cat_stats = dict(n_rows=int(len(halos['z'])), n_painted=int(sel.sum()),
                     log10_Mfof_min_catalogue=float(np.log10(np.nanmin(halos['M']))),
                     log10_Mfof_max_painted=float(np.log10(Mf.max())) if len(Mf) else None,
                     z_max_catalogue=float(halos['z'].max()), z_max_painted=float(z.max()) if len(z) else None,
                     log10_mfof_min_cut=float(lmin), log10_mfof_max_cut=mmax, z_max_cut=float(zmax))
    del halos
    gc.collect()
    t = time.time()
    completeness = hm_completeness_factors(sp, core.LC_ZMAX)
    timings['hm_completeness'] = time.time() - t
    t = time.time()
    cosmo_ccl, cdict, colp = cosmology(sp)
    interp = fof_to_m200c_interpolator(sp, colp, nproc=nproc)
    M200c = interp(np.column_stack([np.log10(Mf), z]))
    timings['fof_to_m200c'] = time.time() - t
    cat_stats['median_log10_M200c_over_Mfof'] = float(np.median(np.log10(M200c/Mf))) if len(Mf) else None
    bpar = P.build_params(tvec, cfg)
    t = time.time()
    y = P.paint(ra, dec, z, M200c, bpar, cosmo_ccl, cdict, nside=nside, z_max=zmax, njobs=njobs)
    timings['paint'] = time.time() - t
    y32 = y.astype(np.float32)
    del y
    mpath = out_dir/core.MAP_NAME if nside == core.NSIDE else out_dir/f'y_tsz_{nside}.npy'
    t = time.time()
    core.atomic_npy(mpath, y32)
    timings['write'] = time.time() - t
    meta = dict(
        version=core.VERSION, sim_id=sim_id, run=str(run), product=mpath.name,
        map=dict(nside=nside, ordering='RING', dtype='float32', units='Compton y (dimensionless)', sky='full',
                 noise='none', pixel_window='HEALPix pixel window of the output NSIDE included (HealPixel kernel)',
                 frame='same as delta_b / kappa_CMB of this run (campaign halo lightcone)', rotations='none'),
        tsz_parameters=th, tsz_parameters_order=list(core.FREE), drawn=theta is None,
        seed=dict(seed=seed, formula="sha256('|'.join([sim_id, 'tsz_pressure', 'tsz_independent_v1', '0']))[:8] "
                  "% (2**32-1); numpy default_rng(seed).random(4) -> uniform in prior (order above)",
                  matter_draw_seed="stable_seed(sim_id, 'baryons', 0) (independent stream)"),
        prior={k: list(v) for k, v in core.PRIOR.items()}, prior_cut='none (user 2026-12-21)',
        painter=prov, wrapper=dict(version=core.VERSION, sha16=core.wrapper_sha(), path=str(HERE)),
        baryonforge=getattr(BaryonForge, '__version__', '?'), lfm_production=dict(path=str(core.LFM),
                                                                                   commit=core.LFM_COMMIT),
        mass_conversion='FoF -> M200c: build_fof_to_m200c_interpolator (h-fixed, own cosmology), b = 0.2',
        njobs=njobs, halos=cat_stats, halo_lightcone=lc, completeness_halo_model=completeness,
        dev_overrides=dict(mmin=mmin, mmax=mmax, theta=theta) if (mmin is not None or mmax is not None or
                                                                   theta is not None) else None,
        map_stats=dict(mean=float(y32.mean(dtype=np.float64)), std=float(y32.std(dtype=np.float64)),
                       max=float(y32.max()), min=float(y32.min()), frac_nonzero=float(np.mean(y32 > 0))),
        timings=timings, host=socket.gethostname(), finished=time.strftime('%F %T'))
    t = time.time()
    meta['map_sha256'] = core.file_sha256(mpath)
    timings['sha256'] = time.time() - t
    meta['timings']['total'] = time.time() - t0
    meta['maxrss'] = rss_gb()
    core.atomic_text(out_dir/core.META_NAME, json.dumps(meta, indent=1) + '\n')
    return meta


# ------------------------------------------------------------------------------------------------------------------
# queue loop (production)
# ------------------------------------------------------------------------------------------------------------------

def _estimate_s(q, default):
    ws = []
    for f in sorted((q.base/'done').glob('*.json'))[-50:]:
        try:
            ws.append(json.loads(f.read_text())['wall_s'])
        except Exception:
            pass
    return float(np.median(ws)) if len(ws) >= 3 else default


def queue_loop(args):
    root = Path(args.root)
    q = cg_queue.Queue(root, core.STAGE)
    gate = cg_queue.Queue(root, core.GATE)
    runs = [Path(l) for l in Path(args.manifest).read_text().split()]
    consecutive, failed_here, n_done = 0, set(), 0
    code_sha = core.wrapper_sha()
    while True:
        if core.stop_requested(root):
            log('STOP / STOP_TSZ present: stop claiming')
            break
        if consecutive >= 2:
            log(f'circuit breaker: {consecutive} consecutive failures in this stream: exit')
            break
        est = _estimate_s(q, 60*args.est_min)
        left = args.deadline - time.time()
        if 1.25*est + 120 > left:
            log(f'deadline: {left:.0f} s left < 1.25 x {est:.0f} s + 120 s: exit')
            break
        run = None
        for r in runs:
            k = cg_queue.key_of(r)
            if k in failed_here or not gate.is_done(k) or not q.claimable(k):
                continue
            if q.claim(k, stream=args.stream):
                run = r
                break
        if run is None:
            log('nothing claimable (generation not DONE yet, or all tSZ DONE/claimed/exhausted): exit')
            break
        key = cg_queue.key_of(run)
        out = core.tsz_dir(run, root)
        t0 = time.time()
        try:
            if out.exists():                       # a previous attempt of this claim: partial products
                shutil.rmtree(out)
            log(f'claimed {key}')
            meta = paint_run(run, out, nproc=args.nproc, gen_root=root)
            ok, reasons, vstats = verify.verify(out, run=run)
            if not ok:
                raise RuntimeError(f'verification failed: {reasons}')
            rec = dict(run=str(run), out=str(out), wall_s=time.time() - t0, stream=args.stream,
                       job=os.environ.get('SLURM_JOB_ID'), host=socket.gethostname(),
                       finished=time.strftime('%F %T'), tsz_parameters=meta['tsz_parameters'],
                       seed=meta['seed']['seed'], map_sha256=meta['map_sha256'],
                       sizes={'y_map': (out/core.MAP_NAME).stat().st_size}, timings=meta['timings'],
                       maxrss=meta['maxrss'], verify=vstats, wrapper_sha=code_sha,
                       painter_commit=meta['painter']['commit'], version=core.VERSION)
            if q.mark_done(key, rec):
                n_done += 1
                consecutive = 0
                log(f'DONE {key} in {rec["wall_s"]:.0f} s')
            else:
                log(f'{key}: claim lost before DONE; products left for the new owner')
        except Exception as e:
            consecutive += 1
            failed_here.add(key)
            tb = traceback.format_exc()
            log(f'FAILED {key}: {type(e).__name__}: {e}\n{tb}')
            q.mark_failed(key, f'{type(e).__name__}: {e} | {tb.splitlines()[-3:]}')
        gc.collect()
    log(f'stream {args.stream}: {n_done} DONE')
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    a1 = sub.add_parser('paint')
    a1.add_argument('runs', nargs='+')
    a1.add_argument('--root', default=str(core.ROOT), help='campaign root holding the generation products')
    a1.add_argument('--out-root', default=None, help='default: ROOT/tsz_maps')
    a1.add_argument('--tag', default='', help='subdirectory suffix (dev variants)')
    a1.add_argument('--log10-mfof-min', type=float, default=None)
    a1.add_argument('--log10-mfof-max', type=float, default=None)
    a1.add_argument('--theta', default=None, help='override: log10_M_c,theta_ej,mu_theta_ej,log10_eta (dev)')
    a1.add_argument('--nside', type=int, default=core.NSIDE)
    a1.add_argument('--nproc', type=int, default=64)
    a1.add_argument('--no-verify', action='store_true')
    a2 = sub.add_parser('queue')
    a2.add_argument('--root', default=str(core.ROOT))
    a2.add_argument('--manifest', required=True)
    a2.add_argument('--deadline', type=float, required=True)
    a2.add_argument('--stream', required=True)
    a2.add_argument('--est-min', type=float, default=12.0)
    a2.add_argument('--nproc', type=int, default=64)
    args = ap.parse_args()
    if args.cmd == 'queue':
        sys.exit(queue_loop(args))
    for r in args.runs:
        r = Path(r)
        base = Path(args.out_root) if args.out_root else Path(args.root)/core.MAPS_DIR
        out = base/(core.rel_of(r) + (f'_{args.tag}' if args.tag else ''))
        th = [float(x) for x in args.theta.split(',')] if args.theta else None
        meta = paint_run(r, out, nproc=args.nproc, nside=args.nside, mmin=args.log10_mfof_min,
                         mmax=args.log10_mfof_max, theta=th, gen_root=args.root)
        msg = f'{core.rel_of(r)}{args.tag}: {meta["halos"]["n_painted"]} halos, <y> {meta["map_stats"]["mean"]:.3e}, ' \
              f'timings {json.dumps({k: round(v, 1) for k, v in meta["timings"].items()})}, rss {meta["maxrss"]}'
        if not args.no_verify and args.nside == core.NSIDE:
            ok, reasons, vs = verify.verify(out, run=r, allow_overrides=True)
            msg += f' | verify {ok} {reasons} {json.dumps(vs)}'
        log(msg)


if __name__ == '__main__':
    main()
