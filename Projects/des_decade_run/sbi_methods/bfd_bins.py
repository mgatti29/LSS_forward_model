"""Where BFD loses Omega_m-sigma_8 information relative to metadetection: linear Fisher (marginalised, mixed IA, log
features, near-fiducial) restricted to tomographic subsets, and the lensing-amplitude ratios between bins."""
import numpy as np, sbim
from linear_fisher import fisher
P, ia_nla, sims, tasks = sbim.params(); sp = sbim.splits()
keep = np.ones(ia_nla.shape, bool); keep[sp['test']] = False
keep &= (np.abs(P['Omega_m'] - .3) < .06) & (np.abs(P['sigma_8'] - .8) < .08)
th = np.stack([P['Omega_m'], P['sigma_8']], -1)[keep]
fid = sp['fid']
for s in ['DESY6', 'BFD']:
    X, _, lab = sbim.features(['mom2'], [s]); lab = [str(l) for l in lab]
    def sub(pred):
        idx = [i for i, l in enumerate(lab) if pred(l.split('|')[1])]
        Z = np.log(np.abs(X[keep][:, idx]) + 1e-30); Z = (Z - Z.mean(0)) / Z.std(0)
        c = fisher(Z, th); J = np.array([[.5 * .8 / np.sqrt(.3 * .3), 1.]])
        return f"Om {np.sqrt(c[0,0]):.3f} s8 {np.sqrt(c[1,1]):.3f} S8 {np.sqrt((J@c@J.T)[0,0]):.4f}"
    print(f'== {s}')
    print('  all bins              ', sub(lambda f: True))
    for b in range(4):
        print(f'  without bin {b}         ', sub(lambda f, b=b: f'{s}:{b}' not in f))
    print('  autos only            ', sub(lambda f: f.split('*')[0] == f.split('*')[1]))
    print('  crosses only          ', sub(lambda f: f.split('*')[0] != f.split('*')[1]))
    # cross-bin lensing amplitudes at 24' (noise free), near-fiducial sims, relative to bin3 x bin3-like reference 2x3
    L = lab
    v = {f: X[fid][:, :, L.index(f'mom2|{f}|24')].mean() for f in [f'{s}:{i}*{s}:{j}' for i in range(4) for j in range(i, 4) if i != j]}
    ref = v[f'{s}:2*{s}:3']
    print('  24\' cross amplitudes / (2x3):', {k.replace(s + ':', ''): round(x / ref, 3) for k, x in v.items()})
