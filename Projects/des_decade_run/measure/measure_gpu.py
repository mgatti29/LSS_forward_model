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
  4. i3pcf (EXPERIMENTAL, --stats i3pcf): inputs of measure_mocks.i3pcf_inputs prepared in the prefetch workers,
     band-limited (statistics.i3pcf.bandlimit: E and B kept for 50 <= l <= 2000, resynthesised and read back on the
     stored pixels) reusing the E/B analysis of step 2 when the set also measures the dST; measured on the GPU by
     summary_statistics_gpu.I3PCFGPU (pixpoint 8.1.0, fixed pair files).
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


def mass_map_alms(mock, cfg, names, timings, keep_EB=False):
    """Data-frame E alm (n_fields, nalm(lmax of maps)), data-frame masks and removed mean shears of the fields of one
    set: the input step of the CPU driver (measure_mocks.Fields.shear_input: non-finite stored pixels zeroed and
    masked, per-bin weighted mean removed), then its mass map in harmonic space.  keep_EB: also return the
    stored-frame (E, B) shear alm of every field (reused by the band-limited i3PCF input, i3pcf_prepare)."""
    m = cfg['maps']
    F = mm.Fields(mock, cfg, '.', {})
    F.src = _FRAME                                  # frame permutations cached per prefetch worker
    alms, masks, means, EBs = [], [], {}, []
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
        EB = ss.shear_EB_alm(e1, e2, m['lmax'])
        alm = ss.data_frame_alm(ss.ks_E_alm(e1, e2, m['lmax'], m['lmin'], EB=EB), m['lmax'], rot)
        if keep_EB:
            EBs.append(EB)
        timings['mass_map'] = timings.get('mass_map', 0.0) + time.time() - t0
        alms.append(alm)
        masks.append(np.packbits(mask))
    means.update(F.means)
    if F.t.get('nonfinite_pixels'):
        timings['nonfinite_pixels'] = timings.get('nonfinite_pixels', 0) + F.t['nonfinite_pixels']
    return (np.array(alms), masks, means) + ((EBs,) if keep_EB else ())


def i3pcf_shares_EB(cfg):
    """The band-limited i3PCF input can reuse the mass maps' E/B analysis: same input map (same mean removal) and
    an alm lmax covering the band."""
    band = mm.i3pcf_bandlimit(cfg)
    return bool(band) and mm.i3pcf_mean_subtraction(cfg) == bool(cfg['maps'].get('mean_subtraction')) \
        and cfg['maps']['lmax'] >= band[1] and cfg['maps'].get('ks_iter', 0) == 0


def i3pcf_prepare(mock, cfg, names, timings, EB=None):
    """i3PCF inputs of one set in a prefetch worker (measure_mocks.i3pcf_inputs, incl. the band limit): observable,
    bins reduced to {idx_, e1, e2}, rotation of the stored frame (None: data frame) and mirror flag."""
    t0 = time.time()
    obs, bins, src, mirror = mm.i3pcf_inputs(mock, cfg, names, EB=EB, frames=_FRAME)
    timings['i3pcf_prepare'] = timings.get('i3pcf_prepare', 0.0) + time.time() - t0
    bins = [{k: np.asarray(x[k]) for k in ('idx_', 'e1', 'e2')} for x in bins]
    return obs, bins, (mock.r if src is not None else None), mirror


_FRAME = {}   # pixel permutations of the rotations, per prefetch worker
_I3PCF = {}   # summary_statistics_gpu.I3PCFGPU per shear observable (device-resident footprint and pairs)


def measure_i3pcf_gpu(mock, cfg, names, prepared=None):
    """i3PCF (EXPERIMENTAL) of one shear set with summary_statistics_gpu.I3PCFGPU: the inputs of the CPU wrapper
    (measure_mocks.i3pcf_inputs: mean subtraction, frames), footprint, weights and pair files of
    measure_mocks.i3pcf_footprint; validated against i3pcf.I3PCF by tests/test_i3pcf_gpu.py."""
    from LSS_forward_model import summary_statistics_gpu as G
    obs, bins, rot, mirror = prepared if prepared is not None else i3pcf_prepare(mock, cfg, names, {})
    if obs not in _I3PCF:
        fp, W, pairs = mm.i3pcf_footprint(cfg, obs, len(names))
        _I3PCF[obs] = G.I3PCFGPU(fp, W, pairs=pairs)
    key = ('sim', rot) if rot is not None else 'data'
    src = None
    if rot is not None and key not in _I3PCF[obs].maps._lut:      # frame permutation only to build the lookup
        src = ss.frame_pixels(1024, rot)
    v = _I3PCF[obs](bins, key=key, src=src, mirror=mirror)
    return v, np.array([f'i3pcf|{obs}|{i}' for i in range(v.size)])


def prepare(task, cfg, todo):
    """Inputs of one task for the GPU (run in a prefetch worker): {set: (alms, packed masks, means)}, parameters."""
    t0 = time.time()
    mock = mm.Mock(*task, cfg)
    timings = {}
    obs_used = sorted({o for st in todo for n in cfg['sets'][st]['fields'] for o in mm.parse_field(n)[0]})
    missing = [str(mock.path(o)) for o in obs_used if not mock.path(o).exists()]
    if missing:
        raise FileNotFoundError(f'missing inputs {missing}')
    out, share = {}, i3pcf_shares_EB(cfg)
    for st, items in todo.items():
        names = cfg['sets'][st]['fields']
        dst = any(x.startswith('dst_') for x, _ in items)
        i3 = any(x == 'i3pcf' for x, _ in items)
        EB = None
        if dst:
            r = mass_map_alms(mock, cfg, names, timings, keep_EB=i3 and share)
            out[st] = r[:3]
            EB = r[3] if len(r) > 3 else None
        if i3:                                      # band limit reuses the mass maps' E/B analysis when possible
            out[('i3pcf', st)] = i3pcf_prepare(mock, cfg, names, timings, EB=EB)
        del EB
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
        if 'i3pcf' in stats:
            items.append(('i3pcf', mm.sha(json.dumps(mm.stat_config(cfg, st, names, 'i3pcf'), sort_keys=True))))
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
        if any(x == 'i3pcf' for x, _ in items):
            t0 = time.time()
            v, l = measure_i3pcf_gpu(mock, cfg, names, inputs.get(('i3pcf', st)))
            timings['i3pcf'] = timings.get('i3pcf', 0.0) + time.time() - t0
            entries.update({f'{st}/i3pcf/values': v, f'{st}/i3pcf/labels': l,
                            f'{st}/i3pcf/config_hash': np.asarray(dict(items)['i3pcf'])})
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
    ap.add_argument('--out')
    ap.add_argument('--rerun', action='store_true')
    ap.add_argument('--worker', default=f'{os.environ.get("SLURM_PROCID", 0)}/{os.environ.get("SLURM_NTASKS", 1)}')
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if args.data:
        import measure_data as md
        cfg = md.data_config(cfg)
        if args.out is None:
            sys.exit('--data needs --out')
        tasks = [(args.data, md.MODEL, md.BARYON, md.ROT)]
    else:
        i, n = map(int, args.worker.split('/'))
        tasks = [(x, m, b, r) for x in args.sims for m in args.models for b in args.baryons for r in args.rots][i::n]
    s = dst_settings(cfg, args)
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))
    gpu = GPU()
    version = code_version()
    mm.log(f'startup (imports, JAX device) {time.time() - T_START:.1f} s')
    mm.log(f'{len(tasks)} tasks on {gpu.device}, sets {args.sets}, stats {args.stats}, dst {s}, '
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

    k = 0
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
    pool.shutdown()
    mm.log(f'done: {done} measured, {failed} failed, {time.time() - t0:.0f} s, GPU peak {gpu.mem():.1f} GiB')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
