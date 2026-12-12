"""Per file: k4 at 3' for every single bin of every sample, relative to the median of the same simulation's 16 tasks."""
import numpy as np, json
from pathlib import Path
from multiprocessing import Pool
A = Path('/global/cfs/cdirs/m5099/des_decade_run_outputs/measurements/lcdm/cpu/extracted')
man = json.load(open(A / 'manifest.json'))
SETS = ['DESY6', 'BFD', 'SGC', 'NGC']
TASKS = [f'{m}_b{b}_r{r}' for m in ('halo', 'nla') for b in (0, 1) for r in range(4)]
def one(sim):
    rows = []
    for t in TASKS:
        z = np.load(A / sim / f'stats_{t}.npz')
        row = []
        for s in SETS:
            lab = z[f'{s}/cumulants/labels']; v = z[f'{s}/cumulants/values']
            for b in range(4):
                row.append(v[list(lab).index(f'k4|{s}:{b}|3')])
        rows.append(row)
    R = np.array(rows)                           # 16 x 16 (set x bin)
    return sim, R
with Pool(64) as p:
    res = p.map(one, man['simulations'], chunksize=4)
cols = [f'{s}:{b}' for s in SETS for b in range(4)]
flags = []
for sim, R in res:
    med = np.median(R, 0)
    ratio = R / med
    for i, t in enumerate(TASKS):
        for j, c in enumerate(cols):
            if ratio[i, j] > 10:
                flags.append(dict(sim=sim, task=t, field=c, ratio=float(ratio[i, j]), k4=float(R[i, j])))
draws = {(f['sim'], f['task'].split('_', 1)[1]) for f in flags}
files = {(f['sim'], f['task']) for f in flags}
from collections import Counter
out = dict(threshold='k4(3 arcmin) > 10 x median of the 16 tasks of the same simulation',
           n_flags=len(flags), n_files=len(files), n_sims=len({f['sim'] for f in flags}),
           n_draws_baryon_rotation=len(draws),
           both_ia_models=sum(1 for s, d in draws if (s, 'halo_' + d) in files and (s, 'nla_' + d) in files),
           by_field=Counter(f['field'] for f in flags), by_ratio={str(t): sum(f['ratio'] > t for f in flags) for t in (10, 100, 1e3, 1e4, 1e6)},
           flags=sorted(flags, key=lambda f: -f['ratio']))
json.dump(out, open('/pscratch/sd/m/mgatti/lcdm_cpu_validation/spikes.json', 'w'), indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k != 'flags'}, indent=1, default=str))
