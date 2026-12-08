#!/usr/bin/env python3
"""Summary of a measure_gpu.py benchmark: per-set GPU time (from the cumulative per-task times in the log),
per-task wall time between completed tasks, preparation time, start-up, JAX peak memory (in use and pool) and,
with --nvsmi, the nvidia-smi peak per GPU.  The first task (compilation) is reported separately.

usage: python bench_gpu_summary.py LOG [LOG ...] [--nvsmi nvsmi.csv --gpu-of LOG=INDEX ...]
"""
import argparse
import re
import numpy as np

pat = re.compile(r'^(\d\d):(\d\d):(\d\d) (\S+) (\S+) b(\d+) r(\d+) (\S+): .*saved \(GPU ([\d.]+) s, prep ([\d.]+) s, '
                 r'GPU peak ([\d.]+) GiB(?:, pool ([\d.]+) GiB)?\)')


def summarise(path):
    tasks, startup = {}, None
    for line in open(path):
        if 'startup' in line:
            startup = float(re.search(r'([\d.]+) s', line).group(1))
        m = pat.match(line)
        if not m:
            continue
        t = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
        key = (m[4], m[5], m[6], m[7])
        tasks.setdefault(key, []).append((t, m[8], float(m[9]), float(m[10]), float(m[11]),
                                          float(m[12]) if m[12] else np.nan))
    keys = list(tasks)
    per_set, prep, wall = [], [], []
    for i, k in enumerate(keys):
        v = tasks[k]
        cum = [x[2] for x in v]
        d = np.diff([0.0] + cum)
        if i > 0:
            per_set += list(d)
            prep.append(v[0][3])
            wall.append(v[-1][0] - tasks[keys[i - 1]][-1][0])
    first = tasks[keys[0]] if keys else []
    peak = max((x[4] for v in tasks.values() for x in v), default=np.nan)
    pool = max((x[5] for v in tasks.values() for x in v), default=np.nan)
    q = lambda a: (np.median(a), np.percentile(a, 16), np.percentile(a, 84), np.min(a), np.max(a)) if len(a) else (np.nan,) * 5
    print(f'{path}: {len(keys)} tasks, {sum(len(v) for v in tasks.values())} set measurements; startup {startup} s; '
          f'first task GPU {first[-1][2] if first else np.nan:.1f} s (compilation)')
    print('  steady per-set GPU s: median %.2f [16-84%%: %.2f-%.2f] min %.2f max %.2f' % q(per_set))
    print('  per-task prep (one worker) s: median %.1f [%.1f-%.1f] min %.1f max %.1f' % q(prep))
    print('  per-task wall between completions s: median %.1f [%.1f-%.1f] min %.1f max %.1f' % q(wall))
    print(f'  JAX peak in use {peak:.1f} GiB, pool {pool:.1f} GiB')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--nvsmi')
    a = ap.parse_args()
    for p in a.logs:
        summarise(p)
    if a.nvsmi:
        mx = {}
        for line in open(a.nvsmi):
            f = [x.strip() for x in line.split(',')]
            if len(f) >= 2:
                mx[f[0]] = max(mx.get(f[0], 0.0), float(f[1].split()[0]))
        print('nvidia-smi peak MiB per GPU:', mx)
