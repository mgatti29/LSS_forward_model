#!/usr/bin/env python3
"""GPU summary statistics of the DES Y6 (mdet, BFD) / DECADE (NGC, SGC) mocks and data: directional spherical
scattering statistics (WPH/ST families, LSS_forward_model.summary_statistics_gpu) and the integrated 3PCF (i3pcf), with one
persistent GPU process per worker.  The GPU counterpart of measure_mocks.py, which it reuses for inputs (Mock),
mean-shear subtraction (Fields.mean_weights), frames, measurement hashes and the output format.

A task is one mock (simulation, IA model, baryon draw b, rotation r) or the observed data (--data).  Per task and set
(the four tomographic bins of one sample: DESY6, BFD, SGC, NGC measured separately):
  1. read the sparse shear maps; per bin: per-bin weighted mean shear removed (maps.mean_subtraction, as on the CPU);
  2. mass-map alm of the production definition (measure_mocks.Fields.prepare: KS E mode, lmin <= l <= lmax of
     'maps', single-pass analysis maps.ks_iter = 0, data frame) computed in harmonic space: ks_E_alm (the KS alm
     without synthesising the E map; identical coefficients) and data_frame_alm (the rotation/mirror to the data
     frame applied exactly to the alm instead of permuting the E map and analysing it again with iter 3; the two
     agree to ~1e-7 of the largest coefficient, tests/test_measure_gpu.py); 2-7x faster than the map route; done by
     --prefetch worker processes (--prep-threads OpenMP threads each) for the next tasks while the GPU measures;
  3. dST: the data-frame E-mode alm (zero padded to statistics.dst.lmax) of the bins, one cached estimator per
     (sample, mask, settings), mask = intersection of the stored pixels of the set's fields (data frame);
     families P00 S1 D01 D11 C01 C11 orientation- (and parity-) averaged (statistics.dst.level), optional raw;
  4. i3pcf (--stats i3pcf; runs after the dST phase, never in GPU memory together with it): per sample and per
     group of aperture scales (statistics.i3pcf.gpu_scale_groups, sized for A100-40GB), the pair geometry is loaded
     once (summary_statistics_gpu.I3PCFGPU) and reused for every task of this worker; inputs from
     measure_mocks.i3pcf_inputs (band limit 50 <= l <= 2000 on E and B, weights, frames; the same for mocks and
     data) prepared by the prefetch workers.  Work is dealt by sample, not by task: worker i/n measures the sets
     sets[i::n] for ALL tasks of the job (four GPUs = one sample each, so each geometry is loaded once per node).
     Output stats_gpu_i3pcf_<SET>_{model}_b{b}_r{r}.npz, one file per sample (written by one process only; dST and
     i3PCF jobs can run independently): <set>/i3pcf_<theta_Q>/{values, labels, config_hash}, one hash per scale
     (restartable per scale); i3pcf_vector() assembles the 218-feature historical vector (70, 50, 30, 110').
Output: stats_gpu_{model}_b{b}_r{r}.npz next to the CPU stats file (or --out/<sim_id>/), entries
<set>/dst_<wavelet>_<FAM>/{values, labels, config_hash} (one hash per family: families are independent and
restartable), <set>/i3pcf/..., params/*, mean_shear/*, meta/json (timings, GPU, code version).  Existing entries
with the same hash are skipped; a different hash is an error unless --rerun.  Written atomically after every set.

usage: measure_gpu.py SIM_DIR [SIM_DIR ...] [--config config/measure.json] [--models halo nla] [--baryons 0 1]
       [--rots 0 1 2 3] [--sets DESY6 BFD SGC NGC] [--stats dst i3pcf] [--families P00 S1 ...]
       [--wavelet complex|real] [--out DIR] [--rerun] [--raw] [--worker I/N] [--prefetch 2] [--prep-threads 8]
       measure_gpu.py --data DATA_DIR --out OUT [...]   (observed maps of make_data_maps.py, catalogue frame)
"""
import argparse
import copy
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

T_START = __import__('time').time()
# before JAX is imported: XLA and ducc's CUDA transforms must share CUDA's stream-ordered pool (the default BFC
# pool keeps what it frees and starves ducc: complex refine 4 runs out of memory on 40 GB; slurm/GPU_ENVIRONMENT.md)
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('XLA_PYTHON_CLIENT_ALLOCATOR', 'cuda_async')
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure_mocks as mm  # noqa: E402
from LSS_forward_model import summary_statistics as ss  # noqa: E402

GPU_STATS = ('dst', 'i3pcf')
I3PCF_FILE = 'stats_gpu_i3pcf'
DST_DEFAULT = dict(wavelet='complex', refine=4, cut=True, pad=8.0, lmax=2047, J_min=6, level='iso_parity',
                   families=['P00', 'S1', 'D01', 'D11', 'C01', 'C11'], mask_rule='intersection')


def dst_settings(cfg, args=None):
    s = dict(DST_DEFAULT, **cfg['statistics'].get('dst', {}))
    if args is not None:
        if args.wavelet:
            s['wavelet'] = args.wavelet
        if args.families:
            s['families'] = args.families
        if args.refine:
            s['refine'] = args.refine
        if args.pad is not None:
            s['pad'] = args.pad
    return s


def family_hash(cfg, set_name, names, fam, s):
    """Measurement hash of one dST family: the map definition, fields, mask rule and estimator settings (not the
    family list)."""
    c = copy.deepcopy(cfg)
    c['statistics']['dst'] = {k: v for k, v in s.items() if k != 'families'}
    c['statistics']['dst']['family'] = fam
    return mm.sha(json.dumps(mm.stat_config(c, set_name, names, 'dst'), sort_keys=True))


# ---------------------------------------------------------------- GPU state kept across tasks
class GPU:
    def __init__(self):
        import jax
        jax.config.update('jax_enable_x64', True)
        self.jax, self.jnp = jax, jax.numpy
        self.device = str(jax.devices()[0])
        self.allocator = os.environ.get('XLA_PYTHON_CLIENT_ALLOCATOR', 'default')
        self.est = {}

    def mem(self, key='peak_bytes_in_use'):
        st = self.jax.devices()[0].memory_stats() or {}
        return st.get(key, 0) / 2**30

    def estimator(self, mask, s, ns):
        from LSS_forward_model import summary_statistics_gpu as D
        key = (mm.sha(np.packbits(mask).tobytes().hex()), json.dumps(s, sort_keys=True), ns)
        if key not in self.est:
            t0 = time.time()
            e = D.DirectionalCrossST(mask, lmax=s['lmax'], J_min=s['J_min'], wavelet=s['wavelet'], cut=s['cut'],
                                     refine=s['refine'], pad=s.get('pad', 0.0), backend='jax')
            for f in D.FAMILIES:
                D.reduction_table(f, ns, e.nj, e.ndir, s['level'])
            self.est[key] = e
            mm.log(f'dST estimator {s["wavelet"]} refine {s["refine"]} for {ns} fields: init {time.time() - t0:.1f} s')
        return self.est[key]


def pad_alm(alm, lmax_in, lmax_out):
    """healpy-layout alm (lmax_in) zero padded to lmax_out."""
    if lmax_in == lmax_out:
        return alm
    import healpy as hp
    out = np.zeros(hp.Alm.getsize(lmax_out), complex)
    l, m = hp.Alm.getlm(lmax_in)
    out[hp.Alm.getidx(lmax_out, l, m)] = alm
    return out


def mass_map_alms(mock, cfg, names, timings):
    """Data-frame E alm (n_fields, nalm(lmax of maps)), data-frame masks and removed mean shears of the fields of one
    set: the input step of the CPU driver (measure_mocks.Fields.shear_input: non-finite stored pixels zeroed and
    masked, per-bin weighted mean removed), then its mass map in harmonic space."""
    m = cfg['maps']
    F = mm.Fields(mock, cfg, '.', {})
    F.src = _FRAME                                  # frame permutations cached per prefetch worker
    alms, masks, means = [], [], {}
    for name in names:
        obs, b = mm.parse_field(name)
        if len(obs) != 1 or cfg['observables'][obs[0]]['kind'] != 'shear':
            raise ValueError(f'{name}: the GPU driver measures single shear samples')
        o = cfg['observables'][obs[0]]
        t0 = time.time()
        e1, e2, mask, _ = F.shear_input(name)          # the CPU driver's input step (non-finite pixels masked)
        rot = mock.r if o['frame'] == 'simulation' else 0
        timings['read'] = timings.get('read', 0.0) + time.time() - t0
        t0 = time.time()
        # = Fields.prepare (ks_E_map + to_data_frame) in harmonic space: the KS alm without the E map, moved to the
        # data frame exactly (to_data_frame's iter-3 re-analysis of the permuted map agrees to ~1e-7)
        if m.get('ks_iter', 0) != 0:
            raise ValueError('the GPU driver implements the single-pass KS (maps.ks_iter = 0)')
        alm = ss.data_frame_alm(ss.ks_E_alm(e1, e2, m['lmax'], m['lmin']), m['lmax'], rot)
        timings['mass_map'] = timings.get('mass_map', 0.0) + time.time() - t0
        alms.append(alm)
        masks.append(np.packbits(mask))
    means.update(F.means)
    if F.t.get('nonfinite_pixels'):
        timings['nonfinite_pixels'] = timings.get('nonfinite_pixels', 0) + F.t['nonfinite_pixels']
    return np.array(alms), masks, means


_FRAME = {}   # pixel permutations of the rotations, per prefetch worker


def i3pcf_scale_hash(cfg, st, names, theta):
    """Configuration hash of one aperture scale of the i3PCF of a set (measure_mocks.stat_config + the scale)."""
    c = mm.stat_config(cfg, st, names, 'i3pcf')
    c['scale'] = int(theta)
    return mm.sha(json.dumps(c, sort_keys=True))


def i3pcf_groups(cfg, obs, scales=None):
    """Groups of aperture scales measured together on one GPU (statistics.i3pcf.gpu_scale_groups[obs] or
    ['default']; else one scale per group), restricted to `scales`; execution layout only, not hashed."""
    from LSS_forward_model.i3pcf import SCALES
    want = [t for t in SCALES if scales is None or t in scales]
    g = cfg['statistics'].get('i3pcf', {}).get('gpu_scale_groups', {})
    groups = g.get(obs, g.get('default')) or [[t] for t in SCALES]
    out = [[t for t in grp if t in want] for grp in groups]
    missing = [t for t in want if not any(t in grp for grp in out)]
    return [grp for grp in out if grp] + [[t] for t in missing]


def i3pcf_vector(entries, st):
    """The historical 218-feature i3PCF vector of a set (scales 70, 50, 30, 110') from the per-scale entries."""
    from LSS_forward_model.i3pcf import SCALES
    return np.concatenate([entries[f'{st}/i3pcf_{t}/values'] for t in SCALES])


def i3pcf_prepare_task(task, cfg, st):
    """Prefetch worker: i3PCF inputs of one set of one task (measure_mocks.i3pcf_inputs incl. the band limit),
    bins reduced to {idx_, e1, e2}, rotation of the stored frame (None: data frame), mirror flag, parameters."""
    t0 = time.time()
    mock = mm.Mock(*task, cfg)
    names = cfg['sets'][st]['fields']
    obs, bins, src, mirror = mm.i3pcf_inputs(mock, cfg, names, frames=_FRAME)
    bins = [{k: np.asarray(x[k]) for k in ('idx_', 'e1', 'e2')} for x in bins]
    params = mm.param_entries(mock.params([obs]))
    return (obs, bins, (mock.r if src is not None else None), mirror), params, time.time() - t0


def _i3pcf_free():
    """Release the device pool and the host memory of a geometry: pixpoint uploads the pairs through CuPy's pinned
    host pool, which otherwise keeps ~30 GB per loaded group (measured: 40 -> 9.5 GB host after freeing)."""
    import ctypes
    import gc
    import cupy as cp
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
    try:
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except OSError:
        pass


class _NodeLock:
    """Node-local exclusive lock (flock on /tmp): one GPU process at a time stages a pair geometry in host memory
    (peak 50-90 GB per group on the host, 256 GB per Perlmutter GPU node shared by four processes)."""

    def __init__(self, name='lfm_i3pcf_geometry.lock'):
        self.path = Path(os.environ.get('I3PCF_LOCK_DIR', '/tmp')) / name

    def __enter__(self):
        import fcntl
        self.f = open(self.path, 'a')
        t = time.time()
        fcntl.flock(self.f, fcntl.LOCK_EX)
        self.waited = time.time() - t
        return self

    def __exit__(self, *exc):
        import fcntl
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def _host_GB():
    return int([x for x in open('/proc/self/status') if x.startswith('VmRSS')][0].split()[1]) / 1e6


def _gpu_used_GB():
    try:
        dev = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]
        return int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits',
                                            '-i', dev]).split()[0]) / 1024
    except Exception:
        return float('nan')


def i3pcf_path(mock, out, st):
    return mm.output_path(mock, out, f'{I3PCF_FILE}_{st}')


def run_i3pcf(tasks, sets, cfg, args, version, pool):
    """i3PCF phase: per set and scale group, load the pair geometry once and measure every task of this worker that
    misses one of those scales.  Returns (done, failed) counts of (task, set, group) measurements."""
    import cupy as cp
    from LSS_forward_model import summary_statistics_gpu as G
    from LSS_forward_model.i3pcf import SCALES
    nf = G.n_features(4)
    done = failed = 0
    for st in sets:
        names = cfg['sets'][st]['fields']
        obs = {o for n in names for o in mm.parse_field(n)[0]}
        if len(obs) != 1:
            raise ValueError(f'i3pcf: set {st} is not a single shear sample')
        obs = obs.pop()
        nf = G.n_features(len(names))
        hashes = {t: i3pcf_scale_hash(cfg, st, names, t) for t in SCALES}
        geometry = None
        for group in i3pcf_groups(cfg, obs, args.i3pcf_scales):
            todo = []
            for task in tasks:
                mock = mm.Mock(*task, cfg)
                ent = mm.read_existing(i3pcf_path(mock, args.out, st))
                need = []
                for t in group:
                    old = ent.get(f'{st}/i3pcf_{t}/config_hash')
                    if old is not None and str(old) != hashes[t] and not args.rerun:
                        raise RuntimeError(f'{mock.sim_id} {st}/i3pcf_{t} measured with another configuration '
                                           f'(--rerun or another --out)')
                    if old is None or args.rerun:
                        need.append(t)
                if need:
                    todo.append((task, need))
            if not todo:
                mm.log(f'i3pcf {st} {group}: complete')
                continue
            if geometry is None:
                geometry = mm.i3pcf_footprint(cfg, obs, len(names))
            fp, W, pairs = geometry
            with _NodeLock() as lock:                     # one host-memory peak per node at a time
                t0 = time.time()
                est = G.I3PCFGPU(fp, W, pairs=pairs, scales=group)
                cp.cuda.Device().synchronize()
                _i3pcf_free()
                t_load = time.time() - t0
            mm.log(f'i3pcf {st} scales {group}: geometry loaded in {t_load:.0f} s (waited {lock.waited:.0f} s), '
                   f'GPU {_gpu_used_GB():.1f} GB, host {_host_GB():.1f} GB, {len(todo)} tasks')
            order = [t for t in SCALES if t in group]          # I3PCFGPU returns the scales in SCALES order
            queue, k = [], 0
            while k < len(todo) or queue:
                while k < len(todo) and len(queue) < max(args.prefetch, 1) + 1:
                    queue.append((todo[k], pool.submit(i3pcf_prepare_task, todo[k][0], cfg, st)))
                    k += 1
                (task, need), fut = queue.pop(0)
                mock = mm.Mock(*task, cfg)
                try:
                    (o, bins, rot, mirror), params, t_prep = fut.result()
                    key = ('sim', rot) if rot is not None else 'data'
                    src = ss.frame_pixels(1024, rot) if rot is not None and key not in est.maps._lut else None
                    cp.cuda.Device().synchronize()
                    t1 = time.time()
                    v = est(bins, key=key, src=src, mirror=mirror)
                    cp.cuda.Device().synchronize()
                    t_gpu = time.time() - t1
                    if v.size != sum(nf[t] for t in order) or not np.all(np.isfinite(v)):
                        raise ValueError(f'i3pcf {st} {group}: {v.size} features, finite {np.all(np.isfinite(v))}')
                    parts = np.split(v, np.cumsum([nf[t] for t in order])[:-1])
                    path = i3pcf_path(mock, args.out, st)
                    entries = mm.read_existing(path)
                    entries.update(params)
                    for t, x in zip(order, parts):
                        if t in need:
                            entries.update({f'{st}/i3pcf_{t}/values': x,
                                            f'{st}/i3pcf_{t}/labels': np.array([f'i3pcf|{obs}|{t}|{i}' for i in range(x.size)]),
                                            f'{st}/i3pcf_{t}/config_hash': np.asarray(hashes[t])})
                    meta = json.loads(str(entries['meta/json'])) if 'meta/json' in entries else {}
                    meta.update(sim=str(mock.sim), sim_id=mock.sim_id, model=mock.model, baryon=mock.b,
                                rotation=mock.r, config=cfg, code=version, maps_hash=mm.maps_hash(cfg),
                                host=os.uname().nodename, date=time.strftime('%Y-%m-%d %H:%M:%S'))
                    meta.setdefault('timings', {})[f'{st}/{"_".join(map(str, order))}'] = dict(
                        prepare=t_prep, gpu=t_gpu, geometry_load=t_load, gpu_used_GB=_gpu_used_GB())
                    entries['meta/json'] = np.asarray(json.dumps(meta, default=str))
                    mm.write_atomic(path, entries)
                    done += 1
                    mm.log(f'{mock.sim_id} {mock.model} b{mock.b} r{mock.r} {st} i3pcf {need} saved '
                           f'(GPU {t_gpu:.2f} s, prep {t_prep:.1f} s)')
                except Exception:
                    failed += 1
                    mm.log(f'FAILED i3pcf {st} {group} {mock.sim} {mock.model} b{mock.b} r{mock.r}\n'
                           f'{traceback.format_exc()}')
            del est
            _i3pcf_free()
    return done, failed


def prepare(task, cfg, todo):
    """Inputs of one task for the GPU (run in a prefetch worker): {set: (alms, packed masks, means)}, parameters."""
    t0 = time.time()
    mock = mm.Mock(*task, cfg)
    timings = {}
    obs_used = sorted({o for st in todo for n in cfg['sets'][st]['fields'] for o in mm.parse_field(n)[0]})
    missing = [str(mock.path(o)) for o in obs_used if not mock.path(o).exists()]
    if missing:
        raise FileNotFoundError(f'missing inputs {missing}')
    out = {st: mass_map_alms(mock, cfg, cfg['sets'][st]['fields'], timings)
           for st, items in todo.items() if any(x.startswith('dst_') for x, _ in items)}
    params = mm.param_entries(mock.params(obs_used))
    timings['prepare_wall'] = time.time() - t0
    return out, params, timings


def _init_worker(threads):
    os.environ['OMP_NUM_THREADS'] = str(threads)


def measure_dst(alms, masks, cfg, s, gpu, raw_out, timings):
    from LSS_forward_model import summary_statistics_gpu as D
    npix = 12 * cfg['maps']['nside'] ** 2
    masks = [np.unpackbits(x, count=npix).astype(bool) for x in masks]
    mask = np.logical_and.reduce(masks) if s['mask_rule'] == 'intersection' else masks[int(s['mask_rule'])]
    est = gpu.estimator(mask, s, len(alms))
    a = np.array([pad_alm(x, cfg['maps']['lmax'], s['lmax']) for x in alms])
    t0 = time.time()
    raw = est.raw(a)
    timings['dst'] = timings.get('dst', 0.0) + time.time() - t0
    t0 = time.time()
    red = D.reduce(raw, level=s['level'])
    timings['dst_reduce'] = timings.get('dst_reduce', 0.0) + time.time() - t0
    if raw_out is not None:
        raw_out.update(raw)
    return red


def todo_items(mock, cfg, sets, stats, s, args):
    """{set: [(entry name, config hash)]} still to measure for one task (same rules as measure_mocks.run_task)."""
    path = mm.output_path(mock, args.out, 'stats_gpu')
    entries = mm.read_existing(path)
    todo = {}
    for st in sets:
        names = cfg['sets'][st]['fields']
        items = []
        if 'dst' in stats:
            for f in s['families']:
                items.append((f'dst_{s["wavelet"]}_{f}', family_hash(cfg, st, names, f, s)))
        for x, h in items:
            old = entries.get(f'{st}/{x}/config_hash')
            if old is not None and str(old) == h and not args.rerun:
                continue
            if old is not None and str(old) != h and not args.rerun:
                raise RuntimeError(f'{path}: {st}/{x} measured with another configuration (--rerun or another --out)')
            todo.setdefault(st, []).append((x, h))
    return todo


def run_task(mock, cfg, todo, prepared, s, args, gpu, version):
    from LSS_forward_model import summary_statistics_gpu as D
    path = mm.output_path(mock, args.out, 'stats_gpu')
    entries = mm.read_existing(path)
    inputs, params, timings = prepared
    t_start = time.time()
    entries.update(params)
    for st, items in todo.items():
        names = cfg['sets'][st]['fields']
        fams = [x.rsplit('_', 1)[1] for x, _ in items if x.startswith('dst_')]
        if fams:
            alms, masks, means = inputs[st]
            entries.update({f'mean_shear/{k}': v for k, v in means.items()})
            raw = {} if args.raw else None
            red = measure_dst(alms, masks, cfg, s, gpu, raw, timings)
            hashes = dict(items)
            for f in fams:
                key = f'{st}/dst_{s["wavelet"]}_{f}'
                entries.update({f'{key}/values': red[f], f'{key}/labels': red[f + '_labels'],
                                f'{key}/config_hash': np.asarray(hashes[f'dst_{s["wavelet"]}_{f}'])})
            if raw is not None:
                entries.update({f'{st}/dst_{s["wavelet"]}_raw/{f}': raw[f] for f in D.FAMILIES})
        timings['gpu_wall'] = time.time() - t_start
        timings['gpu_peak_GiB'] = gpu.mem()
        timings['gpu_pool_peak_GiB'] = gpu.mem('peak_pool_bytes')
        meta = dict(sim=str(mock.sim), sim_id=mock.sim_id, model=mock.model, baryon=mock.b, rotation=mock.r,
                    config=cfg, dst=s, code=version, maps_hash=mm.maps_hash(cfg), timings=timings,
                    host=os.uname().nodename, device=gpu.device, allocator=gpu.allocator, date=time.strftime('%Y-%m-%d %H:%M:%S'))
        entries['meta/json'] = np.asarray(json.dumps(meta, default=str))
        t0 = time.time()
        mm.write_atomic(path, entries)
        timings['write'] = timings.get('write', 0.0) + time.time() - t0
        mm.log(f'{mock.sim_id} {mock.model} b{mock.b} r{mock.r} {st}: {[x for x, _ in items]} saved '
               f'(GPU {time.time() - t_start:.2f} s, prep {timings.get("prepare_wall", 0):.1f} s, '
               f'GPU peak {timings["gpu_peak_GiB"]:.1f} GiB, pool {timings["gpu_pool_peak_GiB"]:.1f} GiB)')
    return timings


def code_version():
    v = mm.code_version()
    from LSS_forward_model import summary_statistics_gpu as D
    v['files'].update({Path(D.__file__).name: mm.sha(Path(D.__file__).read_text())})
    v['somapy'] = D.somapy_version()
    import healpy, jax
    v['versions'] = dict(healpy=healpy.__version__, jax=jax.__version__, numpy=np.__version__)
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sims', nargs='*')
    ap.add_argument('--data', help='observed-data directory of make_data_maps.py (data_<SAMPLE>.npy)')
    ap.add_argument('--config', default=str(HERE/'config/measure.json'))
    ap.add_argument('--models', nargs='+', default=['halo', 'nla'])
    ap.add_argument('--baryons', nargs='+', type=int, default=[0, 1])
    ap.add_argument('--rots', nargs='+', type=int, default=[0, 1, 2, 3])
    ap.add_argument('--sets', nargs='+', default=['DESY6', 'BFD', 'SGC', 'NGC'])
    ap.add_argument('--stats', nargs='+', default=['dst'], choices=GPU_STATS)
    ap.add_argument('--families', nargs='+')
    ap.add_argument('--wavelet', choices=('real', 'complex'))
    ap.add_argument('--refine', type=int)
    ap.add_argument('--pad', type=float, help='row padding [deg] of the cut geometries (default statistics.dst.pad or 0)')
    ap.add_argument('--prefetch', type=int, default=2, help='CPU worker processes preparing the next tasks')
    ap.add_argument('--prep-threads', type=int, default=8, help='OpenMP threads per prefetch worker (healpy)')
    ap.add_argument('--raw', action='store_true', help='also store the unaveraged coefficients (diagnostic)')
    ap.add_argument('--i3pcf-scales', nargs='+', type=int, help='restrict the i3PCF to these aperture scales')
    ap.add_argument('--out')
    ap.add_argument('--rerun', action='store_true')
    ap.add_argument('--worker', default=f'{os.environ.get("SLURM_PROCID", 0)}/{os.environ.get("SLURM_NTASKS", 1)}')
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    i, n = map(int, args.worker.split('/'))
    if args.data:
        import measure_data as md
        cfg = md.data_config(cfg)
        if args.out is None:
            sys.exit('--data needs --out')
        all_tasks = [(args.data, md.MODEL, md.BARYON, md.ROT)]
        tasks = all_tasks if i == 0 else []
    else:
        all_tasks = [(x, m, b, r) for x in args.sims for m in args.models for b in args.baryons for r in args.rots]
        tasks = all_tasks[i::n]
    s = dst_settings(cfg, args)
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))
    gpu = GPU() if 'dst' in args.stats else None     # an i3PCF-only process never initialises JAX on the GPU
    version = code_version()
    mm.log(f'startup (imports, JAX device) {time.time() - T_START:.1f} s')
    mm.log(f'{len(tasks)} tasks on {gpu.device if gpu else "cupy (i3pcf)"}, sets {args.sets}, stats {args.stats}, dst {s}, '
           f'prefetch {args.prefetch} x {args.prep_threads} threads')
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    pool = ProcessPoolExecutor(max(args.prefetch, 1), mp_context=mp.get_context('spawn'),
                               initializer=_init_worker, initargs=(args.prep_threads,))
    queue, failed, t0, done = [], 0, time.time(), 0

    def submit(k):
        x, m, b, r = tasks[k]
        mock = mm.Mock(x, m, b, r, cfg)
        try:
            todo = todo_items(mock, cfg, args.sets, args.stats, s, args)
        except Exception:
            return mock, None, None, traceback.format_exc()
        if not todo:
            mm.log(f'{mock.sim_id} {m} b{b} r{r}: complete')
            return None
        return mock, todo, pool.submit(prepare, (x, m, b, r), cfg, todo), None

    k = 0 if 'dst' in args.stats else len(tasks)
    while k < len(tasks) or queue:
        while k < len(tasks) and len(queue) < max(args.prefetch, 1) + 1:
            q = submit(k)
            k += 1
            if q is not None:
                queue.append(q)
        if not queue:
            break
        mock, todo, fut, err = queue.pop(0)
        try:
            if err:
                raise RuntimeError(err)
            run_task(mock, cfg, todo, fut.result(), s, args, gpu, version)
            done += 1
        except Exception:
            failed += 1
            mm.log(f'FAILED {mock.sim} {mock.model} b{mock.b} r{mock.r}\n{traceback.format_exc()}')
    if 'i3pcf' in args.stats and 'dst' in args.stats:
        # the dST and i3PCF never share GPU memory: JAX keeps its device memory for the life of the process, so the
        # i3PCF phase runs in a fresh process (same arguments, --stats i3pcf)
        pool.shutdown()
        mm.log(f'dST phase: {done} measured, {failed} failed, {time.time() - t0:.0f} s, GPU peak {gpu.mem():.1f} GiB')
        argv = [a for a in sys.argv[1:]]
        k = argv.index('--stats')
        j = k + 1
        while j < len(argv) and not argv[j].startswith('--'):
            j += 1
        argv[k:j] = ['--stats', 'i3pcf']
        if '--worker' not in argv:
            argv += ['--worker', args.worker]
        rc = subprocess.call([sys.executable, '-u', str(Path(__file__).resolve())] + argv)
        sys.exit(1 if failed or rc else 0)
    if 'i3pcf' in args.stats:
        t1 = time.time()
        d, f = run_i3pcf(all_tasks, args.sets[i::n], cfg, args, version, pool)   # by sample: geometry once/node
        done, failed = done + d, failed + f
        mm.log(f'i3pcf phase: {d} measured, {f} failed, {time.time() - t1:.0f} s')
    pool.shutdown()
    mm.log(f'done: {done} measured, {failed} failed, {time.time() - t0:.0f} s'
           + (f', GPU peak {gpu.mem():.1f} GiB' if gpu else ''))
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
