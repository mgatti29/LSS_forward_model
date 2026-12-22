"""Shared constants and pure functions of the CosmoGrid tSZ stage (cg_tsz_v1): parameter draw, provenance, paths.

Kept import-light (numpy, hashlib, json) so the verifier and the cron can use it without BaryonForge/pyccl.
"""
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VERSION = 'cg_tsz_v1'
STAGE = 'tsz'                                     # queue stage: ROOT/queue/tsz
GATE = 'gen'                                      # claim only runs whose generation is DONE (ROOT/queue/gen/done)
ROOT = Path(os.environ.get('CG_ROOT', '/pscratch/sd/m/mgatti/cosmogrid_aux/v1_campaign'))
MAPS_DIR = 'tsz_maps'                             # ROOT/tsz_maps/<grid>/<cosmo>/<run>/ (separate from the gen tree)
STOP_TSZ = 'STOP_TSZ'                             # own pause file; ROOT/STOP (campaign) is honoured as well
PAINTER = Path(os.environ.get('TSZ_PAINTER', '/pscratch/sd/m/mgatti/CMBLensForge_tsz'))
PAINTER_COMMIT = '8185462cf15696cdeaa155c18dbbf7b4a65fc3bb'
PAINTER_CONFIG = PAINTER/'cmblensforge'/'tsz'/'configs'/'tsz_independent_v1.json'
LFM = Path(os.environ.get('LFM_PRODUCTION', '/pscratch/sd/m/mgatti/lfm_sc_lpor_batched'))
LFM_COMMIT = '40fb658'
NSIDE = 2048
NJOBS = 128               # painter SplitJoinParallel splits; FIXED: the float summation order (bits) depends on it
MAP_NAME = f'y_tsz_{NSIDE}.npy'
META_NAME = 'tsz_meta.json'
FREE = ('log10_M_c', 'theta_ej', 'mu_theta_ej', 'log10_eta')
# approved uniform priors (user 2026-12-21); must equal the painter config's prior boxes (checked at run time)
PRIOR = {'log10_M_c': (12.5, 14.8), 'theta_ej': (2.5, 8.0), 'mu_theta_ej': (0.3, 1.0), 'log10_eta': (-1.5, -0.1)}
SEED_TAG = ('tsz_pressure', 'tsz_independent_v1', 0)
# Halo lightcone reach (config switch).  1.5 (default): rebuilt per claim from CosmoGrid pkd_halos.tar.gz with the
# campaign's own functions (cg_adapter + production save_halocatalog, mass limit 13.0), z < 1 rows checked bit-identical
# to the campaign file; 1.0: the campaign halo_lightcone_bary.parquet as is (z < 1).
LC_ZMAX = float(os.environ.get('TSZ_LC_ZMAX', '1.5'))
if LC_ZMAX not in (1.0, 1.5):
    raise ValueError(f'TSZ_LC_ZMAX={LC_ZMAX}: allowed 1.0 (campaign lightcone) or 1.5 (rebuilt)')
LC_MASS_LIMIT = 13.0                              # = campaign BARYONS['mass_cut'] used at lightcone build
LC_TMP = '.lc_tmp'                                # per-claim scratch inside the claim's output dir (wiped with it)
CFS_SLOTS = ('cfs_read', 24)                      # SHARED with generation: same ROOT/locks/cfs_read slots, same cap
LC_COLS = ['log_M', 'redshift', 'ra_deg', 'dec_deg', 'simulation_step']


def stable_seed(*parts):
    """Identical formula to production make_mocks.stable_seed (matter draw: stable_seed(sim_id, 'baryons', 0))."""
    return int.from_bytes(hashlib.sha256('|'.join(map(str, parts)).encode()).digest()[:8], 'big') % (2**32 - 1)


def sim_id_of(run):
    """'/.../raw/grid/cosmo_152014/run_0' -> 'CosmoGridV1/grid/cosmo_152014/run_0' (as in cosmogrid_meta.json)."""
    return 'CosmoGridV1/' + str(run).split('/raw/', 1)[1].strip('/')


def draw_theta(sim_id):
    """Four tSZ parameters, uniform in PRIOR, no rejection; seed stream distinct from the matter draw."""
    seed = stable_seed(sim_id, *SEED_TAG)
    u = np.random.default_rng(seed).random(len(FREE))
    th = {k: float(PRIOR[k][0] + u[i]*(PRIOR[k][1] - PRIOR[k][0])) for i, k in enumerate(FREE)}
    return th, seed


def rel_of(run):
    return str(run).split('/raw/', 1)[1].strip('/')            # grid/cosmo_152014/run_0


def gen_dir(run, root=ROOT):
    return Path(root)/'mocks'/rel_of(run)


def tsz_dir(run, root=ROOT):
    return Path(root)/MAPS_DIR/rel_of(run)


def file_sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def wrapper_sha():
    """sha256 (16 hex) of this stage's code: core, driver, verifier, halo-model completeness."""
    h = hashlib.sha256()
    for f in ('cg_tsz_core.py', 'cg_tsz.py', 'cg_tsz_verify.py', 'hm_completeness.py'):
        h.update((HERE/f).read_bytes())
    return h.hexdigest()[:16]


def painter_provenance():
    """Painter clone must be at PAINTER_COMMIT with an unmodified cmblensforge/tsz; returns provenance dict."""
    head = subprocess.run(['git', '-C', str(PAINTER), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(['git', '-C', str(PAINTER), 'status', '--porcelain', '--', 'cmblensforge'],
                           capture_output=True, text=True).stdout.strip()
    if head != PAINTER_COMMIT or dirty:
        raise RuntimeError(f'painter clone {PAINTER} at {head} (want {PAINTER_COMMIT}), modified: {dirty[:200]!r}')
    cfg = json.loads(PAINTER_CONFIG.read_text())
    for k in FREE:
        if tuple(cfg['free_parameters'][k]['prior']) != PRIOR[k]:
            raise RuntimeError(f'painter prior of {k} {cfg["free_parameters"][k]["prior"]} != approved {PRIOR[k]}')
    return dict(repo='git@github.com:mgatti29/CMBLensForge.git', branch='tsz-pressure-painter', commit=head,
                path=str(PAINTER), config=cfg['name'], config_sha256=file_sha256(PAINTER_CONFIG))


def atomic_text(path, text):
    path = Path(path)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    tmp.write_text(text)
    os.replace(tmp, path)


def atomic_npy(path, arr):
    path = Path(path)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    with open(tmp, 'wb') as fh:
        np.save(fh, arr)
    os.replace(tmp, path)


def rows_sha256(parquet, zmax=1.0):
    """(sha256, n) of the rows with z < zmax (columns LC_COLS, raw encoded values), sorted, i.e. row-order independent."""
    import pyarrow.parquet as pq
    t = pq.read_table(parquet, columns=LC_COLS)
    z = t.column('redshift').to_numpy()
    m = z < int(round(zmax*1e4))
    rec = np.zeros(int(m.sum()), [(c, t.column(c).type.to_pandas_dtype()) for c in LC_COLS])
    for c in LC_COLS:
        rec[c] = t.column(c).to_numpy()[m]
    rec.sort(order=LC_COLS)
    return hashlib.sha256(rec.tobytes()).hexdigest(), int(m.sum())


def build_lightcone(run, tmp_dir, root=ROOT, zmax=LC_ZMAX, nproc=32):
    """Halo lightcone of RUN to z < zmax in tmp_dir/halo_lightcone.parquet with the campaign's functions (read-only
    imports of cg_adapter and the frozen production save_halocatalog).  The CosmoGrid tar read is done inside the
    campaign-wide CFS semaphore shared with generation.  Returns (path, info)."""
    import sys
    import time
    sys.path.insert(0, str(HERE.parent))
    sys.path.insert(0, str(HERE.parent/'production'))
    import cg_adapter as cga
    import cg_queue
    sys.path.insert(0, str(LFM))
    from LSS_forward_model.halos import save_halocatalog
    run, tmp_dir = Path(run), Path(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sp = json.loads((gen_dir(run, root)/'cosmogrid_meta.json').read_text())['sims_parameters']
    shells_info, _ = cga.shells_info_from_table(cga.load_shell_table(run), sp)
    steps = np.asarray(shells_info['Step'])[np.asarray(shells_info['z_near']) < zmax].astype(int)
    t, info = {}, {}
    t0 = time.time()
    with cg_queue.Slots(root, *CFS_SLOTS) as sl:
        t['extract_fof'] = cga.extract_fof(run, steps, tmp_dir)
    t['cfs_wait'] = sl.waited
    t1 = time.time()
    fstats = cga.write_package_fof(tmp_dir, steps)
    t['convert_fof'] = time.time() - t1
    for f in (tmp_dir/'raw').glob('*'):
        f.unlink()
    t1 = time.time()
    out = tmp_dir/'halo_lightcone.parquet'
    save_halocatalog(shells_info, sp, max_redshift=zmax, halo_snapshots_path=str(tmp_dir), catalog_path=str(out),
                     log10_mass_limit=LC_MASS_LIMIT, include_ia_shapes=False, nproc=nproc)
    t['halo_lightcone'] = time.time() - t1
    for f in (tmp_dir/'fof').glob('*'):
        f.unlink()
    t['total'] = time.time() - t0
    info.update(steps=[int(steps.min()), int(steps.max())], n_steps=int(len(steps)), timings=t,
                cfs_bytes_read=int((run/'pkd_halos.tar.gz').stat().st_size),     # + the small shell_info member
                cfs_files=['pkd_halos.tar.gz (whole gzip stream)', 'compressed_shells.npz:shell_info (small member)'],
                fof_min_particles=int(min(v['min_particles'] for v in fstats.values())),
                parquet_bytes=int(out.stat().st_size))
    return out, info


def stop_requested(root=ROOT):
    return (Path(root)/'STOP').exists() or (Path(root)/STOP_TSZ).exists()
