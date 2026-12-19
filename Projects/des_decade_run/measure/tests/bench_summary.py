#!/usr/bin/env python3
"""Summarise bench_node.sh: throughput, per-step times, peak RSS / node memory / scratch, CPU utilisation.
usage: bench_summary.py BENCH_ROOT [CORES_PER_NODE=128]"""
import json
import sys
from pathlib import Path
import numpy as np

root, cores = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 128
rows = []
for d in sorted(root.glob('K*_T*'), key=lambda p: int(p.name[1:].split('_')[0])):
    if not (d/'summary.txt').exists():
        continue
    K, T = int(d.name[1:].split('_T')[0]), int(d.name.split('_T')[1])
    wall = int((d/'summary.txt').read_text().split('wall=')[1].split()[0])
    tim = []
    for f in d.glob('out_w*/**/stats_*.npz'):
        with np.load(f) as z:
            tim.append(json.loads(str(z['meta/json']))['timings'])
    mem = np.loadtxt(d/'mem.log', usecols=1) if (d/'mem.log').stat().st_size else np.array([0.0])
    keys = ['read', 'mass_map', 'rotate', 'smooth', 'write', 'read_scratch', 'stat_moments', 'stat_peaks',
            'stat_minkowski', 'stat_pdf', 'stat_cumulants', 'total']
    mean = {k: float(np.mean([t.get(k, 0.0) for t in tim])) for k in keys}
    cpu = float(np.sum([t['cpu_s'] for t in tim]))
    rows.append(dict(K=K, T=T, tasks=len(tim), wall_s=wall, tasks_per_node_hour=3600*len(tim)/wall,
                     core_hours_per_task=cores*wall/3600/len(tim), cpu_utilisation=cpu/(wall*cores),
                     maxrss_GB=float(np.max([t['maxrss_GB'] for t in tim])),
                     node_mem_peak_GB=float(mem.max()/1e3), node_mem_base_GB=float(mem[0]/1e3),
                     scratch_peak_GB=float(np.max([t['scratch_peak_GB'] for t in tim])), mean_step_s=mean))
for r in rows:
    print(f"K={r['K']:3d} T={r['T']:3d} tasks={r['tasks']:3d} wall={r['wall_s']:5d}s  {r['tasks_per_node_hour']:6.1f} tasks/node-h"
          f"  {r['core_hours_per_task']:5.2f} core-h/task  CPU util {r['cpu_utilisation']:.2f}  maxRSS {r['maxrss_GB']:.1f} GB"
          f"  node mem {r['node_mem_base_GB']:.0f}->{r['node_mem_peak_GB']:.0f} GB  scratch/task {r['scratch_peak_GB']:.1f} GB")
    print('     mean s/task:', {k: round(v) for k, v in r['mean_step_s'].items()})
(root/'bench_summary.json').write_text(json.dumps(rows, indent=1) + '\n')
