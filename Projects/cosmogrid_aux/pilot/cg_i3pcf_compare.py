#!/usr/bin/env python3
"""Compare i3PCF outputs of the benchmark modes (base = frozen production command, fast = cg_i3pcf_fast.py):
per file and scale, bit identity, max |diff| / max |value|, config_hash equality; plus timing breakdown from the logs."""
import json
import re
import sys
from pathlib import Path

import numpy as np

B = Path('/pscratch/sd/m/mgatti/cosmogrid_aux/v0_pilot/i3pcf_bench')
res = dict(n=0, bit_identical=0, hash_equal=0, max_rel=0.0, worst=None)
for fb in sorted((B/'base').rglob('stats_gpu_i3pcf_*.npz')):
    ff = B/'fast'/fb.relative_to(B/'base')
    a, b = np.load(fb, allow_pickle=True), np.load(ff, allow_pickle=True)
    for k in a.files:
        if not k.endswith('/values'):
            continue
        x, y = np.asarray(a[k], float), np.asarray(b[k], float)
        res['n'] += 1
        res['bit_identical'] += int(np.array_equal(x, y))
        h = k[:-len('values')] + 'config_hash'
        res['hash_equal'] += int(str(a[h]) == str(b[h]))
        rel = float(np.max(np.abs(x - y))/max(np.max(np.abs(x)), 1e-300))
        if rel > res['max_rel']:
            res['max_rel'], res['worst'] = rel, f'{fb.relative_to(B/"base")}:{k}'
timing = {}
for mode in ('base', 'fast'):
    loads, waits, gpu, prep = [], [], [], []
    for f in sorted((B/'logs').glob(f'{mode}_*.log')):
        t = f.read_text()
        loads += [float(v) for v in re.findall(r'geometry loaded in (\d+) s', t)]
        waits += [float(v) for v in re.findall(r'waited (\d+) s', t)]
        gpu += [float(v) for v in re.findall(r'\(GPU ([\d.]+) s, prep', t)]
        prep += [float(v) for v in re.findall(r'prep ([\d.]+) s\)', t)]
        ph = re.findall(r'i3pcf phase: (\d+) measured, (\d+) failed, (\d+) s', t)
        timing.setdefault(mode, {}).setdefault('phase_s', []).append(ph[-1] if ph else None)
    timing[mode].update(n_loads=len(loads), load_s_sum=sum(loads), wait_s_sum=sum(waits), n_units=len(gpu),
                        gpu_s_median=float(np.median(gpu)) if gpu else None, gpu_s_sum=sum(gpu),
                        prep_s_median=float(np.median(prep)) if prep else None)
res['timing'] = timing
print(json.dumps(res, indent=1))
out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
if out:
    out.write_text(json.dumps(res, indent=1) + '\n')
