#!/usr/bin/env python3
"""Collect the per-task outputs of measure_mocks.py into row-aligned arrays for the SBI.

Every row is one task (simulation, IA model, baryon draw, rotation) and is the same row in every (set, statistic) array,
so the separately measured samples (DESY6 metadetection, BFD, DECADE SGC, NGC) can be concatenated into joint data
vectors later.  A task enters only if all requested (set, statistic) entries are present; tasks missing any are listed
and left out (never padded).  The configuration hash and the labels of each (set, statistic) must be identical across
tasks (error otherwise), so all rows share one feature definition.

Parameters (one row per task; a key absent from a task, e.g. halo-IA parameters of an NLA task, is NaN or ''): keys whose value is identical for all observables of a task (cosmology, baryonification, IA draw - one
draw is shared by the four samples) go to params/shared/<key> (error if they differ); the others (dm, dz, source
clustering, n(z) realisation, IA noise fraction) to params/<observable>/<key>.

usage: collect_stats.py OUT.npz ROOT [ROOT ...] [--sets DESY6 BFD SGC NGC]
                        [--stats moments peaks minkowski pdf cumulants minkowski_corrected]
  minkowski_corrected (since 2026-12-19, measured alongside the historical minkowski): outputs measured before it
  existed lack it; collect them with an explicit --stats list without it.
  ROOT: a measure_mocks.py --out directory (<ROOT>/<suite>/<run>/stats_*.npz) or a simulation directory.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

SAMPLES = ('DESY6', 'BFD', 'SGC', 'NGC')
PER_SAMPLE = ('dm', 'dz', 'bias_sc', 'bias_sc_slope', 'ia_noise_fraction', 'idx_rel_nz',
              # SC prescription lpor_v2 provenance (2026-12-18): per-sample product, footprint cut, prior box, c_t
              'sc_removal', 'decade_fd_mask', 'decade_fd_mask_sha256', 'bias_sc_prior', 'sc_norm_c')
STATS = ('moments', 'peaks', 'minkowski', 'pdf', 'cumulants', 'minkowski_corrected')   # = measure_mocks.CPU_STATS


def task_files(root):
    root = Path(root)
    files = sorted(root.glob('stats_*.npz')) or sorted(root.glob('*/*/stats_*.npz'))
    if not files:
        sys.exit(f'no stats_*.npz in {root} or {root}/<suite>/<run>/')
    return files


def stack(values):
    """Stack per-task parameter values (arrays of one shape) or keep them as JSON strings."""
    arrs = [np.asarray(v) for v in values]
    if all(a.dtype.kind in 'biuf' and a.shape == arrs[0].shape for a in arrs):
        return np.stack(arrs)
    return np.asarray([str(a) if a.dtype.kind == 'U' else json.dumps(a.tolist()) for a in arrs])


def fill(d, order):
    """Values of one parameter in row order; rows without it (e.g. halo-IA keys in NLA tasks) get NaN (numeric) or ''."""
    first = np.asarray(next(iter(d.values())))
    blank = np.full(first.shape, np.nan) if first.dtype.kind in 'biuf' else np.asarray('')
    return [d.get(i, blank) for i in order]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('roots', nargs='+')
    ap.add_argument('--sets', nargs='+', default=list(SAMPLES))
    ap.add_argument('--stats', nargs='+', default=list(STATS))
    args = ap.parse_args()
    want = [(s, x) for s in args.sets for x in args.stats]

    rows, values, ref, incomplete = [], {k: [] for k in want}, {}, []
    params = []
    for f in (f for r in args.roots for f in task_files(r)):
        with np.load(f, allow_pickle=False) as z:
            missing = [f'{s}/{x}' for s, x in want if f'{s}/{x}/values' not in z.files]
            if missing:
                incomplete.append((str(f), missing))
                continue
            meta = json.loads(str(z['meta/json']))
            for s, x in want:
                h, lab = str(z[f'{s}/{x}/config_hash']), z[f'{s}/{x}/labels']
                if (s, x) not in ref:
                    ref[s, x] = (h, lab)
                elif ref[s, x][0] != h or not np.array_equal(ref[s, x][1], lab):
                    sys.exit(f'{f}: {s}/{x} has another configuration hash or labels than the first task')
                values[s, x].append(z[f'{s}/{x}/values'])
            p = {}
            for k in z.files:
                if k.startswith('params/'):
                    _, obs, key = k.split('/', 2)
                    p.setdefault(obs, {})[key] = z[k]
        rows.append((meta['sim_id'], meta['model'], int(meta['baryon']), int(meta['rotation']), str(f)))
        params.append(p)
    if not rows:
        sys.exit('no complete task')

    keys = [r[:4] for r in rows]
    if len(set(keys)) != len(keys):
        sys.exit('duplicate tasks (same simulation, model, baryon draw, rotation) among the roots')
    order = sorted(range(len(rows)), key=lambda i: keys[i])

    # split parameters: the galaxy samples of a task share cosmology, baryonification and the IA draw (one draw for
    # all four samples), checked here; PER_SAMPLE keys are drawn per sample; the auxiliary nuisance/IA parameter
    # files are kept as they are
    shared, per_obs = {}, {}
    for i in order:
        p, samples = params[i], [o for o in params[i] if o in SAMPLES]
        for o in p:
            for k, v in p[o].items():
                if o in samples and k not in PER_SAMPLE:
                    for q in samples:
                        if k not in p[q] or not np.array_equal(p[q][k], v):
                            sys.exit(f'{rows[i][4]}: parameter {k} differs between samples {o} and {q}')
                    shared.setdefault(k, {})[i] = v
                else:
                    per_obs.setdefault(o, {}).setdefault(k, {})[i] = v
    shared = {k: fill(d, order) for k, d in shared.items()}
    per_obs = {o: {k: fill(d, order) for k, d in dd.items()} for o, dd in per_obs.items()}

    out = {'index/sim_id': np.asarray([rows[i][0] for i in order]), 'index/model': np.asarray([rows[i][1] for i in order]),
           'index/baryon': np.asarray([rows[i][2] for i in order]), 'index/rotation': np.asarray([rows[i][3] for i in order]),
           'index/file': np.asarray([rows[i][4] for i in order])}
    for s, x in want:
        out[f'{s}/{x}/values'] = np.stack([values[s, x][i] for i in order])
        out[f'{s}/{x}/labels'] = ref[s, x][1]
        out[f'{s}/{x}/config_hash'] = np.asarray(ref[s, x][0])
    out.update({f'params/shared/{k}': stack(v) for k, v in shared.items()})
    out.update({f'params/{o}/{k}': stack(v) for o, d in per_obs.items() for k, v in d.items()})
    out['incomplete'] = np.asarray([json.dumps(x) for x in incomplete])
    np.savez(args.out, **out)

    print(f'{len(rows)} tasks -> {args.out}; {len(incomplete)} incomplete left out')
    for s in args.sets:
        n = {x: out[f'{s}/{x}/values'].shape[1] for x in args.stats}
        print(f'  {s}: {sum(n.values())} features {n}')
    print(f'  joint ({" + ".join(args.sets)}): {sum(out[f"{s}/{x}/values"].shape[1] for s, x in want)} features')
    print(f'  shared parameters: {len(shared)}, per-observable: { {o: len(d) for o, d in per_obs.items()} }')


if __name__ == '__main__':
    main()
