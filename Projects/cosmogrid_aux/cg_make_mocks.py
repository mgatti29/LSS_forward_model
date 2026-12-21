#!/usr/bin/env python3
"""DES Y6 (mdet, BFD) / DECADE (NGC, SGC) mocks from CosmoGridV1 gravity-only runs with the production pipeline.

Wraps Projects/des_decade_run/make_mocks.py of the production worktree (tag des_decade_v0.4, imported as a module,
not modified): the production Sample objects (catalogues, n(z)/m realisations, lpor_v2 SC products, DECADE C0.3
footprint cut), nuisance draws, baryon prior and seeds (stable_seed), baryonify_density_shells, lensing fields and
make_mock are called unchanged.  Only the simulation reader differs (cg_adapter): CosmoGrid NSIDE-2048 uint16 counts
and native FoF files instead of Gower/Hypatia tarballs.

Per run (stages restartable through <stage>_done.json):
  density : read compressed_shells.npz, production harmonic downgrade to NSIDE 1024 (counts, float64 in memory)
  halos   : FoF steps with z < 1 from pkd_halos.tar.gz -> package legacy records -> halos.save_halocatalog
            (production lightcone assembly; M_FoF > 1e13 Msun, z < 1, no IA shapes) -> halos.load_halo_catalog
            (no_calib=True, mass_cut 13.0), exactly the production baryon-stage selection
  baryons : ONE baryon draw b = 0 from the production prior (make_mocks.BARYON_PRIORS, seed stable_seed(sim_id,
            'baryons', 0)), maps.baryonify_density_shells on the downgraded counts (particles=...)
  mocks   : lensing fields (shear) of the baryonified density; per rotation r and sample: production nuisance draws
            (n(z)/m realisation, SC bias + slope, noise seeds), make_mock with the NLA path at A_IA = eta_IA = 0
            (no intrinsic alignments: IA_shear identically zero, never computed); output
            mock_noia_b0_r{r}_{sample}.npy (production format, float32) + parameters
  --dmo   : also the same mocks from the gravity-only density (same nuisance/noise seeds) in <out>_dmo/ (pilot only)

--kappa-cmb: noiseless CMB-lensing convergence with the production maps.make_kappa_cmb (CosmoGrid counts reader);
--keep-delta-b: keep delta_b_1024_0.npy (both permanent products in the two-stage campaign).  No IA halo lightcone.  Never touches CosmoGrid's baryonified_shells.npz.

usage: cg_make_mocks.py RUN [RUN ...] --out-root DIR [--rots 0 1 2 3] [--samples DESY6 BFD NGC SGC] [--dmo]
                        [--nproc 64] [--mock-procs 4] [--keep-density] [--keep-halos]
RUN: CosmoGrid run directory, e.g. /global/cfs/cdirs/des/cosmogrid/raw/grid/cosmo_000001/run_0
Output: OUT_ROOT/<grid|fiducial|benchmarks>/<cosmo>/<run>/
"""
import argparse
import copy
import gc
import json
import os
import resource
import sys
import time
import traceback
from pathlib import Path

import healpy as hp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cg_adapter as cga                                                       # noqa: E402
sys.path.insert(0, str(HERE/'production'))
import cg_queue                                                                 # noqa: E402
import cg_verify_gen                                                            # noqa: E402

PROD = cga.LFM/'Projects'/'des_decade_run'
sys.path.insert(0, str(PROD))
sys.path.insert(0, str(cga.LFM))
import make_mocks as mm                                                        # noqa: E402  (production driver)
import footprint_cut                                                            # noqa: E402
from LSS_forward_model.cosmology import make_cosmo_bundle                       # noqa: E402
from LSS_forward_model.halos import save_halocatalog, load_halo_catalog          # noqa: E402
from LSS_forward_model.maps import (build_shells, compute_lensing_fields,         # noqa: E402
                                    baryonify_density_shells, draw_params_from_specs, load_or_save_updated_params,
                                    fork_pool)

MODEL = 'noia'
NOIA = {'A_IA': 0.0, 'eta_IA': 0.0, 'IA_model': 'none (NLA path at A_IA = 0)'}


def rss():
    return {'self_GB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
            'children_GB': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/2**20}


def atomic_save(path, arr):
    """np.save to a temporary name in the same directory, then os.replace: a reader (or a restart) never sees a
    truncated product under the final name."""
    path = Path(path)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    with open(tmp, 'wb') as fh:
        np.save(fh, arr)
    os.replace(tmp, path)


def atomic_text(path, text):
    path = Path(path)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    tmp.write_text(text)
    os.replace(tmp, path)


def out_dir_for(run, root):
    rel = str(run).split('/raw/', 1)[1]          # grid/cosmo_000001/run_0
    return Path(root)/rel


def zero_ia_fields(fields):
    """IA_shear identically zero without memory: read-only broadcast views shaped like the shear planes."""
    g = fields['gamma']
    zero = np.broadcast_to(np.zeros((1, 1), dtype=g.dtype), (1, g.shape[-1]))
    fields['IA_shear'] = [zero]*len(g)
    return fields


def make_samples(names):
    fd = footprint_cut.mask_paths()                 # production: DECADE C0.3 footprint cut
    samples = {n: mm.Sample(n, fd_mask=fd.get(n)) for n in names}
    for s in samples.values():
        s.setup_sc(mm.SC_CFG.get('sc_noise_norm'))
    return samples


def _gomp_set_threads(n):
    """omp_set_num_threads(n) on every libgomp loaded in this process (healpy/ducc/glass use the env's libgomp)."""
    import ctypes
    for p in sorted({l.split()[-1] for l in open('/proc/self/maps') if 'gomp' in l.split()[-1]}):
        ctypes.CDLL(p).omp_set_num_threads(n)


def lensing_fields_forked(density, shells, pars_camb, nthreads):
    """maps.compute_lensing_fields (production call: shear only, float32) run in a forked child with nthreads
    OpenMP threads; the parent stays OpenMP-single-threaded, so the forked mock workers never inherit a libgomp
    thread team (libgomp is not fork-safe and threadpoolctl fails in this env: pilot deadlocks).  The arrays come
    back through /dev/shm .npy files."""
    import multiprocessing
    tmp = Path('/dev/shm')/f'cgaux_fields_{os.getpid()}'
    tmp.mkdir(exist_ok=True)

    def child():
        _gomp_set_threads(nthreads)
        f = compute_lensing_fields(density, shells, pars_camb, mm.NSIDE, do_kappa=False, do_shear=True, do_IA=False,
                                   dtype=np.float32)
        keys = []
        for k, v in f.items():
            np.save(tmp/f'{k}.npy', np.asarray(v))
            keys.append(k)
        (tmp/'keys.json').write_text(json.dumps(keys))

    p = multiprocessing.get_context('fork').Process(target=child)
    p.start()
    p.join()
    if p.exitcode != 0:
        raise RuntimeError(f'lensing-field child exited with {p.exitcode}')
    fields = {}
    for k in json.loads((tmp/'keys.json').read_text()):
        fields[k] = np.load(tmp/f'{k}.npy')
        (tmp/f'{k}.npy').unlink()
    (tmp/'keys.json').unlink()
    tmp.rmdir()
    return fields


class SafeForkedMap:
    """make_mocks.ForkedMap, except that the job stays registered in make_mocks._FORKED until .get() returns: a pool
    worker that exits is replaced by a fork that still finds the job (ForkedMap drops it after the pool starts, so a
    replacement worker fails with KeyError; seen in the pilot).  Results are identical (make_mock seeds itself)."""

    def __init__(self, fn, n, procs):
        self.fn, self.n, self.key = fn, n, id(self)
        mm._FORKED[self.key] = fn
        self.pool = fork_pool(min(procs, n)) if procs > 1 and n > 1 else None
        if self.pool is not None:
            self.res = self.pool.map_async(mm._forked_call, [(self.key, k) for k in range(n)], chunksize=1)

    def get(self):
        try:
            if self.pool is None:
                return [self.fn(k) for k in range(self.n)]
            return self.res.get()
        finally:
            if self.pool is not None:
                self.pool.close()
                self.pool.join()
            mm._FORKED.pop(self.key, None)


def _mock_ok(path):
    """An existing mock counts only if it loads completely (truncated files are regenerated)."""
    if not path.exists():
        return False
    try:
        m = np.load(path, allow_pickle=True).item()
        return all(np.isfinite(np.asarray(m[b]['e1'])).all() for b in range(4))
    except Exception:
        return False


def mocks_for_density(density, out, sim_id, sims_parameters, cosmo_bundle, shells_info, shells, samples, args,
                      p_b, timings, tag):
    out.mkdir(parents=True, exist_ok=True)
    mm.check_prescription(out, args.sc_signature)
    scn = args.sc_signature['sc_noise_norm']
    todo = [(r, s) for r in args.rots for s in args.samples if not _mock_ok(out/f'mock_{MODEL}_b0_r{r}_{s}.npy')]
    if not todo:
        return
    t0 = time.time()
    fields = lensing_fields_forked(density, shells, cosmo_bundle['pars_camb'], args.lensing_threads)
    fields['density'] = density
    zero_ia_fields(fields)
    timings[f'lensing_fields_{tag}'] = time.time() - t0
    mm.log(f'{tag}: lensing fields in {time.time() - t0:.0f} s ({args.lensing_threads} OpenMP threads, forked)')
    provenance = dict(sim_id=sim_id, git=mm.git_hash(), float32=sorted(mm.FLOAT32), save_extra=sorted(mm.SAVE_EXTRA),
                      driver='Projects/cosmogrid_aux/cg_make_mocks.py', density=tag)
    # all (rotation, sample) mocks of this density in one pool (BFD first): make_mock seeds itself from
    # (sim_id, b, r, sample), so the result does not depend on the grouping
    t0 = time.time()
    nuisance, geometry = {}, {}
    for r in sorted({r for r, _ in todo}):
        nuisance[r] = mm.nuisance_for(out, samples, args.samples, sim_id, 0, r)
        for s in [s for rr, s in todo if rr == r]:
            geometry[r, s] = mm.shells_for(samples[s], nuisance[r][s], shells_info)
    order = sorted(todo, key=lambda rs: (not samples[rs[1]].is_bfd, rs[0]))
    res = SafeForkedMap(lambda k: mm.make_mock(samples[order[k][1]], 'nla', NOIA, None, p_b,
                                               nuisance[order[k][0]][order[k][1]], *geometry[order[k]][2:],
                                               cosmo_bundle, fields, order[k][0], sc_noise_norm=scn)[0],
                        len(order), args.mock_procs).get()
    for (r, s), mock in zip(order, res):
        mock['IA_params'] = NOIA
        mock['provenance'] = provenance
        mock['sims_parameters']['IA_model'] = 'none'
        atomic_save(out/f'mock_{MODEL}_b0_r{r}_{s}.npy', mock)
    timings[f'mocks_{tag}'] = time.time() - t0
    timings[f'mocks_{tag}_n'] = len(order)
    mm.log(f'{tag}: {len(order)} mocks in {time.time() - t0:.0f} s ({args.mock_procs} procs)')
    del fields
    gc.collect()


_KAPPA_COUNTS = {}


def _kappa_ok(out):
    for t in ('dmo', 'b0'):
        e, _ = cg_verify_gen._finite_npy(out/f'kappa_cmb_2048_{t}.npy', (cg_verify_gen.NPIX_K,))
        if e:
            return False
    return True


def _cg_read_counts(path_simulation, step):
    """maps._read_counts replacement for maps.make_kappa_cmb: the CosmoGrid NSIDE-2048 counts of `step`, from the
    array already in memory (inherited by the forked readers)."""
    return _KAPPA_COUNTS['counts'][_KAPPA_COUNTS['step2idx'][int(step)]]


def kappa_cmb(run, out, sim_id, shells, steps, cosmo_bundle, density, timings):
    """Noiseless CMB-lensing convergence with the production maps.make_kappa_cmb (unchanged; Born, source z = 1100,
    NSIDE 2048, native shells z <= 2 from the CosmoGrid counts + coshirex lognormal ladder to 1100, baryon
    correction from delta_b (z < 1.5 shells) + edge transfer above l = 2048); seed stable_seed(sim_id, 'kappa_cmb').
    Only the shell reader is redirected to the CosmoGrid counts (maps._read_counts).  Outputs kappa_cmb_2048_{dmo,b0}.npy
    (float32 RING) + kappa_cmb_2048_meta.json, exactly the production file names."""
    import LSS_forward_model.maps as maps_mod
    t0 = time.time()
    _KAPPA_COUNTS['step2idx'] = {int(st): i for i, st in enumerate(steps)}
    orig = maps_mod._read_counts
    maps_mod._read_counts = _cg_read_counts
    try:
        kappa, meta = maps_mod.make_kappa_cmb(str(run), shells, steps, cosmo_bundle, delta_b={0: density},
                                              seed=mm.stable_seed(sim_id, 'kappa_cmb'), nproc=16)
    finally:
        maps_mod._read_counts = orig
        _KAPPA_COUNTS.clear()
    for k, m in kappa.items():
        atomic_save(out/f'kappa_cmb_2048_{"dmo" if k == "dmo" else f"b{k}"}.npy', m)
    meta = {k: (np.asarray(v).tolist() if isinstance(v, (list, np.ndarray)) else v) for k, v in meta.items()}
    meta['reader'] = 'CosmoGrid compressed_shells.npz counts (NSIDE 2048) via cg_make_mocks._cg_read_counts'
    atomic_text(out/'kappa_cmb_2048_meta.json', json.dumps(meta, indent=1, default=float) + '\n')
    timings['kappa_cmb'] = time.time() - t0
    mm.log(f'kappa_CMB in {timings["kappa_cmb"]:.0f} s', meta.get('transfer'))
    gc.collect()


def process_run(run, args, samples):
    run = Path(run)
    out = out_dir_for(run, args.out_root)
    out.mkdir(parents=True, exist_ok=True)
    rel = str(run).split('/raw/', 1)[1]
    sim_id = f'CosmoGridV1/{rel}'
    mm.LOG_TAG[0] = sim_id
    if (out/'mocks_done.json').exists() and (not args.dmo or (Path(str(out) + '_dmo')/'mocks_done.json').exists()) \
            and (args.dmo_only or not args.kappa_cmb or not cg_verify_gen.problems(out)):
        mm.log('done already (verified)')
        return
    timings, io = {}, {}
    row = cga.metainfo_row(run)
    sp, meta = cga.sims_parameters_from_row(row)
    cosmo_bundle = make_cosmo_bundle(sp)
    si = cga.load_shell_table(run)
    shells_info, _ = cga.shells_info_from_table(si, sp)
    shells, steps, _ = build_shells(shells_info)
    (out/'cosmogrid_meta.json').write_text(json.dumps(dict(
        sim_id=sim_id, run=str(run), sims_parameters=sp, cosmogrid=meta,
        shells_info={k: np.asarray(v).tolist() for k, v in shells_info.items()},
        conventions=dict(Omega_m='includes neutrinos', sigma_8='total matter (CosmoGrid s8 = CAMB total)',
                         m_nu='sum 0.06 eV = 3 x 0.02 eV degenerate', wa=0.0,
                         shells='CosmoGrid z in [0, 3.5], 69 shells; Step = 140 - i',
                         density='production harmonic downgrade 2048 -> 1024 of particle counts',
                         halos='PKDGRAV FoF b=0.2, nMinMembers 150, M_FoF (rho_crit L^3 units), lightcone by '
                               'halos.save_halocatalog'),
        production_tag='des_decade_v0.4', package_git=mm.git_hash()), indent=1, default=float) + '\n')

    # --- density -------------------------------------------------------------------------------------------
    t0 = time.time()
    with cg_queue.Slots(args.queue_root or args.scratch, 'cfs_read', args.cfs_readers) as sl:
        counts, t_read = cga.read_counts(run)
    timings['cfs_read_wait'] = sl.waited
    io['compressed_shells_bytes'] = (run/'compressed_shells.npz').stat().st_size
    timings['read_shells'] = t_read
    t1 = time.time()
    counts_lo = cga.downgrade_counts(counts, mm.NSIDE, nproc=min(args.nproc, len(counts)))
    if args.kappa_cmb and not args.dmo_only and not _kappa_ok(out):
        _KAPPA_COUNTS['counts'] = counts                  # NSIDE 2048 counts kept for kappa_CMB (6.9 GB uint16)
    del counts
    gc.collect()
    timings['downgrade'] = time.time() - t1
    mm.log(f'density: read {t_read:.0f} s, downgrade {timings["downgrade"]:.0f} s')
    dmo = np.empty(counts_lo.shape, np.float32)
    for i in range(len(counts_lo)):
        m = counts_lo[i].mean()
        dmo[i] = (counts_lo[i]/m - 1.0) if m != 0 else 0.0*counts_lo[i]
    if args.keep_density:
        atomic_save(out/'delta_dmo_1024.npy', dmo)

    if args.dmo_only:       # gravity-only mocks only (noise calibration across N-body runs); no halos, no baryons
        del counts_lo
        gc.collect()
        p_d = copy.deepcopy(sp)
        p_d['cosmogrid'] = meta
        p_d['baryons'] = 'none (gravity-only)'
        mocks_for_density(dmo, out, sim_id, sp, cosmo_bundle, shells_info, shells, samples, args, p_d, timings, 'dmo')
        done = dict(sim_id=sim_id, timings=timings, io=io, maxrss=rss(), git=mm.git_hash(), samples=args.samples,
                    rots=args.rots, model=MODEL, density='gravity-only', finished=time.strftime('%Y-%m-%d %H:%M:%S'))
        atomic_text(out/'mocks_done.json', json.dumps(done, indent=1) + '\n')
        return

    # --- halos -----------------------------------------------------------------------------------------------
    halo_cat = out/'halo_lightcone_bary.parquet'
    work = Path(args.scratch)/rel
    if not halo_cat.exists():
        zmax = mm.BARYONS['max_z_halo_catalog']
        hsteps = np.asarray(shells_info['Step'])[np.asarray(shells_info['z_near']) < zmax].astype(int)
        t0 = time.time()
        with cg_queue.Slots(args.queue_root or args.scratch, 'cfs_read', args.cfs_readers) as sl:
            timings['extract_fof'] = cga.extract_fof(run, hsteps, work)
        timings['cfs_read_wait'] = timings.get('cfs_read_wait', 0) + sl.waited
        io['pkd_halos_bytes'] = (run/'pkd_halos.tar.gz').stat().st_size
        t1 = time.time()
        fstats = cga.write_package_fof(work, hsteps)
        timings['convert_fof'] = time.time() - t1
        t1 = time.time()
        tmp = halo_cat.with_name('halo_lightcone_bary.tmp.parquet')
        save_halocatalog(shells_info, sp, max_redshift=zmax, halo_snapshots_path=str(work), catalog_path=str(tmp),
                         log10_mass_limit=mm.BARYONS['mass_cut'], include_ia_shapes=False,
                         nproc=min(32, args.nproc))
        os.replace(tmp, halo_cat)
        timings['halo_lightcone'] = time.time() - t1
        (out/'fof_stats.json').write_text(json.dumps(fstats) + '\n')
        if not args.keep_halos:
            for d in ('raw', 'fof'):
                for f in (work/d).glob('*'):
                    f.unlink()
        mm.log(f'halos: extract {timings["extract_fof"]:.0f} s, convert {timings["convert_fof"]:.0f} s, '
               f'lightcone {timings["halo_lightcone"]:.0f} s')
    t0 = time.time()
    mass_cut = mm.BARYONS['mass_cut'] if args.mass_cut is None else args.mass_cut     # log10 M_FoF [Msun]
    halos = load_halo_catalog(str(halo_cat), cosmo_bundle['colossus_params'], sp, mass_cut, no_calib=True)
    io['baryon_halo_mass_cut_log10Msun'] = float(mass_cut)
    halos = {k: v[halos['z'] < mm.BARYONS['max_z_halo_catalog']] for k, v in halos.items()}
    timings['load_halos'] = time.time() - t0
    n_halos = int(len(halos['z']))

    # --- baryons (one draw, b = 0) --------------------------------------------------------------------------
    dens_path = out/'delta_b_1024_0.npy'
    if cg_verify_gen._finite_npy(dens_path, (cg_verify_gen.NSHELL, cg_verify_gen.NPIX_LO))[0] is None:
        density = np.load(dens_path)
    else:
        np.random.seed(mm.stable_seed(sim_id, 'baryons', 0))
        values = draw_params_from_specs(mm.BARYON_PRIORS)
        bpar = load_or_save_updated_params(str(out) + '/', mm.BARYONS['base_params_path'], 'sys_baryo_0.npy', values,
                                           overwrite=True)[0]
        mm.log('baryon draw 0:', {k: float(v) for k, v in values.items()}, f'{n_halos} halos')
        t0 = time.time()
        particles = [counts_lo[i] for i in range(len(counts_lo))]
        density = baryonify_density_shells(str(out) + '/', sp, cosmo_bundle['cosmo_pyccl'], halos, [bpar], mm.NSIDE,
                                           shells_info, shells, cosmo_bundle['pars_camb'], particles=particles,
                                           nproc=min(args.nproc, mm.BARYON_PROCS),
                                           seed=mm.stable_seed(sim_id, 'lognormal shells'))[0]
        timings['baryonify'] = time.time() - t0
        mm.log(f'baryonified in {timings["baryonify"]:.0f} s')
        del particles
        if args.keep_density or args.keep_delta_b:
            atomic_save(dens_path, density)
    del counts_lo, halos
    if 'counts' in _KAPPA_COUNTS:
        kappa_cmb(run, out, sim_id, shells, steps, cosmo_bundle, density, timings)
    gc.collect()
    p_b = copy.deepcopy(sp)
    p_b.update(np.load(out/'sys_baryo_0.npy', allow_pickle=True)[1])
    p_b['cosmogrid'] = meta

    # --- mocks ------------------------------------------------------------------------------------------------
    mocks_for_density(density, out, sim_id, sp, cosmo_bundle, shells_info, shells, samples, args, p_b, timings,
                      'baryonified')
    if args.dmo:
        p_d = copy.deepcopy(sp)
        p_d['cosmogrid'] = meta
        p_d['baryons'] = 'none (gravity-only)'
        out_d = Path(str(out) + '_dmo')
        mocks_for_density(dmo, out_d, sim_id, sp, cosmo_bundle, shells_info, shells, samples, args, p_d, timings,
                          'dmo')
    del density, dmo
    gc.collect()
    done = dict(sim_id=sim_id, timings=timings, io=io, n_halos_baryonified=n_halos, maxrss=rss(),
                git=mm.git_hash(), samples=args.samples, rots=args.rots, model=MODEL,
                finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    atomic_text(out/'mocks_done.json', json.dumps(done, indent=1) + '\n')
    if args.dmo:
        (Path(str(out) + '_dmo')/'mocks_done.json').write_text(json.dumps(done, indent=1) + '\n')
    mm.log('done', json.dumps(timings))


def _estimate_s(q, default_s):
    """Median wall of the last 30 verified runs (all streams, all jobs), or the default."""
    recs = sorted((q.base/'done').glob('*.json'), key=lambda f: f.stat().st_mtime)[-30:]
    walls = []
    for f in recs:
        try:
            walls.append(float(json.loads(f.read_text())['wall_s']))
        except Exception:
            pass
    return float(np.median(walls)) if len(walls) >= 3 else default_s


def backlog_bytes(root):
    """Bytes of mocks of generation-DONE runs whose CPU statistics are not DONE (from the done records)."""
    gdir, cdir = Path(root)/'queue'/'gen'/'done', Path(root)/'queue'/'cpu'/'done'
    cpu = {f.stem for f in cdir.glob('*.json')} if cdir.exists() else set()
    tot = 0
    for f in gdir.glob('*.json'):
        if f.stem not in cpu:
            try:
                tot += json.loads(f.read_text())['sizes']['mocks']
            except Exception:
                tot += 1.3e9
    return tot


def aux_code_sha():
    """sha256 of the aux code that generates and verifies (this driver, adapter, queue, verifier); recorded in every
    DONE record, checked by cg_cron.py against the frozen value (code drift -> STOP)."""
    import hashlib
    h = hashlib.sha256()
    for f in (HERE/'cg_make_mocks.py', HERE/'cg_adapter.py', HERE/'production'/'cg_queue.py',
              HERE/'production'/'cg_verify_gen.py'):
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def queue_loop(args, samples):
    q = cg_queue.Queue(args.queue_root, 'gen')
    runs = [Path(l) for l in args.manifest.read_text().split()]
    n_done, n_failed, consecutive = 0, 0, 0
    failed_here = set()                      # runs this stream failed: left to other streams / later jobs
    code_sha = aux_code_sha()
    while True:
        if cg_queue.stop_requested(args.queue_root):
            mm.log('queue: STOP file present: stop claiming')
            break
        if consecutive >= 2:
            mm.log(f'queue: circuit breaker: {consecutive} consecutive failures in this stream: exit')
            break
        est = _estimate_s(q, 60*args.est_min)
        left = args.deadline - time.time() if args.deadline else np.inf
        if left < 1.15*est + 180:
            mm.log(f'queue: {left/60:.1f} min left < 1.15 x {est/60:.1f} min + 3: stop claiming')
            break
        bl = backlog_bytes(args.queue_root)
        if bl > args.max_backlog_tb*1e12:
            mm.log(f'queue: mock backlog {bl/1e12:.2f} TB > {args.max_backlog_tb} TB (CPU statistics behind): stop claiming')
            break
        try:
            q.reap()                        # claims of preempted / cancelled jobs become claimable again
        except Exception as e:
            mm.log(f'queue: reap failed ({e})')
        picked = None
        for run in runs:
            k = cg_queue.key_of(run)
            if k in failed_here or not q.claimable(k):
                continue
            if q.claim(k, args.stream):
                picked = run
                break
        if picked is None:
            mm.log('queue: nothing left to claim')
            break
        out = out_dir_for(picked, args.out_root)
        if q.is_done(k) or not q.owns(k):  # finished or lost meanwhile: never touch its directory
            mm.log(f'queue: {k} done or claim lost before start: skipped')
            if q.owns(k):
                q.release(k, 'released (already done)')
            continue
        if out.exists():                    # previous attempt (preempted / failed): never reuse partial outputs
            for f in out.iterdir():
                if f.is_file():
                    f.unlink()
        t0 = time.time()
        try:
            process_run(picked, args, samples)
            bad = cg_verify_gen.problems(out)
        except Exception:
            bad = ['exception: ' + traceback.format_exc()]
        mm.LOG_TAG[0] = ''
        if bad:
            q.mark_failed(k, '; '.join(bad))
            mm.log(f'queue: {k} FAILED verification/exception: {bad[:3]}')
            n_failed += 1
            consecutive += 1
            failed_here.add(k)
        else:
            rec = dict(run=str(picked), out=str(out), wall_s=time.time() - t0, stream=args.stream,
                       job=os.environ.get('SLURM_JOB_ID'), task=os.environ.get('SLURM_ARRAY_TASK_ID'),
                       host=os.uname().nodename, finished=time.strftime('%F %T'), sizes=cg_verify_gen.sizes(out),
                       baryon_draw={kk: float(v) for kk, v in
                                    np.load(out/'sys_baryo_0.npy', allow_pickle=True)[1].items()},
                       mocks_done=json.loads((out/'mocks_done.json').read_text()), aux_code_sha=code_sha)
            if q.mark_done(k, rec):
                mm.log(f'queue: {k} DONE in {rec["wall_s"]/60:.1f} min')
                n_done += 1
            else:
                mm.log(f'queue: {k} verified but claim no longer ours: not marked DONE')
            consecutive = 0
        gc.collect()
    mm.log(f'queue: stream {args.stream} finished: {n_done} done, {n_failed} failed')
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='*', type=Path)
    ap.add_argument('--queue-root', type=Path, default=None,
                    help='work-queue mode (campaign): claim runs of --manifest one at a time from ROOT/queue/gen, '
                         'generate from a clean run directory, verify (production/cg_verify_gen.py), mark DONE')
    ap.add_argument('--manifest', type=Path, default=None)
    ap.add_argument('--deadline', type=float, default=None, help='epoch seconds: no new run is claimed unless it is '
                                                                 'expected to finish before this')
    ap.add_argument('--stream', default='s0')
    ap.add_argument('--cfs-readers', type=int, default=24, help='campaign-wide cap on streams reading CosmoGrid files '
                                                                 'from CFS at once (production/cg_queue.Slots)')
    ap.add_argument('--input-readers', type=int, default=48, help='queue mode: campaign-wide cap on streams loading the '
                                                                   'staged catalogues at once')
    ap.add_argument('--max-backlog-tb', type=float, default=2.0, help='queue mode: do not claim while generated-but-not-'
                                                                      'CPU-measured mocks exceed this (TB)')
    ap.add_argument('--est-min', type=float, default=40.0, help='per-run duration estimate before measurements exist')
    ap.add_argument('--out-root', type=Path, required=True)
    ap.add_argument('--scratch', type=Path, default=Path('/pscratch/sd/m/mgatti/cosmogrid_aux/scratch'))
    ap.add_argument('--samples', nargs='+', default=['DESY6', 'BFD', 'NGC', 'SGC'])
    ap.add_argument('--rots', nargs='+', type=int, default=[0, 1, 2, 3])
    ap.add_argument('--dmo', action='store_true')
    ap.add_argument('--nproc', type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument('--mock-procs', type=int, default=16)
    ap.add_argument('--lensing-threads', type=int, default=32)
    ap.add_argument('--keep-density', action='store_true')
    ap.add_argument('--keep-halos', action='store_true')
    ap.add_argument('--keep-delta-b', action='store_true', help='save delta_b_1024_0.npy (permanent product)')
    ap.add_argument('--kappa-cmb', action='store_true', help='noiseless kappa_CMB (production make_kappa_cmb)')
    ap.add_argument('--mass-cut', type=float, default=None,
                    help='log10 M_FoF [Msun] of the baryonified halos (default: production 13.0); a common cut above '
                         'the highest CosmoGrid FoF floor (e.g. 13.61) makes the selection cosmology-independent')
    ap.add_argument('--dmo-only', action='store_true', help='gravity-only mocks only, in the run directory itself')
    args = ap.parse_args()
    mm.NPROC = args.nproc
    mm.FLOAT32 = {'outputs', 'fields'}
    sc_noise_norm = mm.SC_CFG.get('sc_noise_norm')
    args.sc_signature = dict(prescription=mm.SC_CFG.get('prescription', 'custom'), sc_noise_norm=sc_noise_norm,
                             decade_fd_mask=True, sc_config=mm.SC_CFG)
    assert args.sc_signature['prescription'] == 'lpor_v2' and sc_noise_norm == 'lpor'
    mm.log('package', mm.git_hash(), 'SC', args.sc_signature['prescription'])
    t0 = time.time()
    if args.queue_root is not None:      # campaign: cap simultaneous ~40 GB input loads from the pscratch staging
        with cg_queue.Slots(args.queue_root, 'input_read', args.input_readers) as sl:
            mm.log(f'input-read slot after {sl.waited:.0f} s')
            samples = make_samples(args.samples)
    else:
        samples = make_samples(args.samples)
    mm.log(f'samples loaded in {time.time() - t0:.0f} s')
    gc.collect()
    gc.freeze()
    if args.queue_root is not None:
        sys.exit(queue_loop(args, samples))
    failed = []
    for run in args.runs:
        try:
            process_run(run, args, samples)
        except Exception:
            mm.log('FAILED\n' + traceback.format_exc())
            failed.append(str(run))
        gc.collect()
    if failed:
        mm.log('FAILED runs:', *failed)
        sys.exit(3)


if __name__ == '__main__':
    main()
