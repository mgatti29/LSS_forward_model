import json, numpy as np
from pathlib import Path
A = Path('/global/cfs/cdirs/m5099/des_decade_run_outputs/measurements/lcdm/cpu/extracted')
s = json.load(open('/pscratch/sd/m/mgatti/lcdm_cpu_validation/spikes.json'))
man = json.load(open(A / 'manifest.json'))
flag = {f['sim'] for f in s['flags'] if f['ratio'] > 100}
P = []
for sim in man['simulations']:
    z = np.load(A / sim / 'stats_halo_b0_r0.npz')
    P.append((sim, float(z['params/DESY6/Omega_m']), float(z['params/DESY6/sigma_8']), float(z['params/DESY6/M_c']), float(z['params/DESY6/theta_ej'])))
Om = np.array([p[1] for p in P]); s8 = np.array([p[2] for p in P]); f = np.array([p[0] in flag for p in P])
S8 = s8 * np.sqrt(Om / 0.3)
print('flagged sims (ratio>100):', f.sum(), 'of', len(P))
for name, x in (('Omega_m', Om), ('sigma_8', s8), ('S8', S8)):
    q = np.quantile(x, [0, .25, .5, .75, 1])
    print(name, 'flagged median', np.median(x[f]).round(3), 'all median', np.median(x).round(3),
          'fraction flagged per quartile', [round(f[(x >= q[i]) & (x <= q[i + 1])].mean(), 3) for i in range(4)])
b = {}
for fl in s['flags']:
    if fl['ratio'] > 100: b[fl['task'].split('_')[1]] = b.get(fl['task'].split('_')[1], 0) + 1
print('by baryon draw (ratio>100 flags):', b)
