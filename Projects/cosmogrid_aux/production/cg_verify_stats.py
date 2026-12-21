#!/usr/bin/env python3
"""Completeness check of the statistics of one simulation before its mocks may be deleted.

  cg_verify_stats.py cpu STATS_DIR [--rots 0 1 2 3]
      stats_noia_b0_r<r>.npz for every rotation, each loadable and containing, for every sample in
      {DESY6, NGC, SGC, BFD} and every CPU statistic in {moments, peaks, minkowski, pdf, cumulants,
      minkowski_corrected}, the keys <sample>/<stat>/config_hash and a non-empty <sample>/<stat>/values.
  cg_verify_stats.py gpu STATS_DIR [--dst-rots 0 1 2 3] [--i3pcf-rots 0 1 2 3]
      dST: stats_gpu_noia_b0_r<r>.npz with <sample>/dst_complex_<F>/{config_hash, values} for the 6 families;
      i3PCF: stats_gpu_i3pcf_<sample>_noia_b0_r<r>.npz with <sample>/i3pcf_<theta>/{config_hash, values} for
      theta in {30, 50, 70, 110} (measure.json gpu_scale_groups).
Exit status 0 if complete, 1 otherwise (missing items are printed).  Statistics files are written after each sample
set by the measurement codes, so the presence of a file alone does not prove completeness.
"""
import argparse
import sys
import zipfile
from pathlib import Path

import numpy as np

SETS = ['DESY6', 'NGC', 'SGC', 'BFD']
CPU_STATS = ['moments', 'peaks', 'minkowski', 'pdf', 'cumulants', 'minkowski_corrected']
DST_FAMILIES = ['P00', 'S1', 'D01', 'D11', 'C01', 'C11']
I3PCF_SCALES = [30, 50, 70, 110]


def _hashes(path):
    z = np.load(path, allow_pickle=True)
    return {k[:-len('/config_hash')]: str(z[k]) for k in z.files if k.endswith('/config_hash')}


def check(path, groups, expected=None):
    """Problems of one npz: every group needs prefix/config_hash (equal to the frozen campaign value when `expected`
    is given) and a non-empty, all-finite prefix/values."""
    if not path.exists():
        return [f'{path.name}: missing']
    try:
        z = np.load(path, allow_pickle=True)
        files = set(z.files)
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as e:
        return [f'{path.name}: unreadable ({e})']
    miss = []
    for g in groups:
        try:
            if f'{g}/config_hash' not in files:
                miss.append(f'{path.name}: {g}/config_hash')
                continue
            if expected is not None and str(z[f'{g}/config_hash']) != expected.get(g):
                miss.append(f'{path.name}: {g}/config_hash {z[f"{g}/config_hash"]} != frozen {expected.get(g)}')
                continue
            v = np.asarray(z[f'{g}/values']) if f'{g}/values' in files else np.zeros(0)
            if v.size == 0:
                miss.append(f'{path.name}: {g}/values empty')
            elif v.dtype.kind in 'fc' and not np.isfinite(v).all():
                miss.append(f'{path.name}: {g}/values non-finite')
        except Exception as e:                   # truncated member
            miss.append(f'{path.name}: {g} unreadable ({type(e).__name__})')
    return miss


# frozen reference statistics (pilot, same frozen code/config): config_hash per group must match these
REF = {'cpu': Path(__file__).resolve().parent/'frozen_ref'/'cpu',     # copies of pilot r0 files (frozen code)
       'gpu': Path(__file__).resolve().parent/'frozen_ref'/'gpu'}


def problems(kind, d, model='noia', rots=(0, 1, 2, 3), dst_rots=(0, 1, 2, 3), i3pcf_rots=(0, 1, 2, 3), ref=True):
    d, m = Path(d), model
    miss = []
    if kind == 'cpu':
        exp = _hashes(REF['cpu']/f'stats_{m}_b0_r0.npz') if ref else None
        for r in rots:
            miss += check(d/f'stats_{m}_b0_r{r}.npz', [f'{s}/{t}' for s in SETS for t in CPU_STATS], exp)
    else:
        exp = _hashes(REF['gpu']/f'stats_gpu_{m}_b0_r0.npz') if ref else None
        for r in dst_rots:
            miss += check(d/f'stats_gpu_{m}_b0_r{r}.npz', [f'{s}/dst_complex_{f}' for s in SETS for f in DST_FAMILIES],
                          exp)
        for r in i3pcf_rots:
            for s in SETS:
                e = _hashes(REF['gpu']/f'stats_gpu_i3pcf_{s}_{m}_b0_r0.npz') if ref else None
                miss += check(d/f'stats_gpu_i3pcf_{s}_{m}_b0_r{r}.npz', [f'{s}/i3pcf_{t}' for t in I3PCF_SCALES], e)
    return miss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=('cpu', 'gpu'))
    ap.add_argument('stats_dir', type=Path)
    ap.add_argument('--rots', nargs='+', type=int, default=[0, 1, 2, 3])
    ap.add_argument('--dst-rots', nargs='+', type=int, default=[0, 1, 2, 3])
    ap.add_argument('--i3pcf-rots', nargs='+', type=int, default=[0, 1, 2, 3])
    ap.add_argument('--model', default='noia')
    ap.add_argument('--no-ref', action='store_true', help='do not compare config_hash with the frozen reference')
    args = ap.parse_args()
    d, ap_ref = args.stats_dir, not args.no_ref
    miss = problems(args.kind, args.stats_dir, args.model, args.rots, args.dst_rots, args.i3pcf_rots, ap_ref)
    if miss:
        print(f'INCOMPLETE {args.kind} {d}: {len(miss)} missing; ' + '; '.join(miss[:8]))
        sys.exit(1)
    print(f'COMPLETE {args.kind} {d}')


if __name__ == '__main__':
    main()
