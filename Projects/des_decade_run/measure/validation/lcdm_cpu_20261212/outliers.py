import numpy as np, json, sys
from pathlib import Path
A = Path('/global/cfs/cdirs/m5099/des_decade_run_outputs/measurements/lcdm/cpu/extracted')
r = json.load(open('/pscratch/sd/m/mgatti/lcdm_cpu_validation/report.json'))
STATS = ['moments', 'peaks', 'minkowski', 'pdf', 'cumulants']
SETS = ['DESY6', 'BFD', 'SGC', 'NGC']
out = {}
for o in r['outlier_files'][:30:2]:
    sim, task = o['file'].rsplit('/', 1)
    z = np.load(A / sim / f'stats_{task}.npz')
    m, b, rr = task.split('_')
    # compare with the same sim, other tasks (same IA model, other baryon/rotation)
    others = [np.load(A / sim / f'stats_{m}_b{bb}_r{r2}.npz') for bb in (0, 1) for r2 in range(4) if (f'b{bb}', f'r{r2}') != (b, rr)]
    rows = []
    for st in SETS:
        for x in STATS:
            k = f'{st}/{x}/values'
            v = z[k]; O = np.array([q[k] for q in others])
            med = np.median(O, 0); sd = O.std(0) + 1e-300
            d = np.abs(v - med) / sd
            i = int(np.argmax(d))
            rows.append((float(d.max()), st, x, str(z[f'{st}/{x}/labels'][i]), float(v[i]), float(med[i]), int((d > 10).sum())))
    rows.sort(reverse=True)
    meta = json.loads(str(z['meta/json']))
    out[o['file']] = dict(As=float(z['params/DESY6/As']), s8=float(z['params/DESY6/sigma_8']), Om=float(z['params/DESY6/Omega_m']),
                          code=meta['code']['git'][:7], host=meta.get('host'),
                          worst=[dict(z_vs_sibs=round(a, 1), set=s, stat=x, label=l, value=v, sib_median=mm, n_gt10=n) for a, s, x, l, v, mm, n in rows[:6]])
    print(o['file'], json.dumps(out[o['file']], indent=None)[:1500], flush=True)
json.dump(out, open('/pscratch/sd/m/mgatti/lcdm_cpu_validation/outliers.json', 'w'), indent=1)
