"""Analytic sweep: expected global pixel-noise moments of configurations A (historical), B (per-realisation
variance), C (variance + 4th moment; features data/sc/total) for every simulation x sample x (b, s), rotation 0.
usage: analytic.py SAMPLE  -> OUT/analytic_SAMPLE.json"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, '/pscratch/sd/m/mgatti/lfm_push_20261205')
sys.path.insert(0, '/global/u2/m/mgatti/LSS_forward_model/Projects/sc_noise_unified')
from LSS_forward_model.cosmology import recover_shell_info, read_sims_params
from LSS_forward_model.maps import apply_nz_shifts_and_build_shells
from LSS_forward_model.source_clustering import load_SC_calibration
import scnu

G = '/global/cfs/cdirs/m5099/GowerSt2'
DENS = '/pscratch/sd/m/mgatti/sc_noise_unified/density'
CACHE = '/pscratch/sd/m/mgatti/sc_noise_unified/cache'
OUT = '/global/cfs/cdirs/m5099/des_decade_run_outputs/sc_noise_unified/v1'
DD = '/pscratch/sd/m/mgatti/lfm_push_20261205/Projects/des_decade_run/data'
SIMS = {'fid_1_big': (f'{G}/Fiducial/1_big', f'{G}/Fiducial/1_big/delta_1024.npy')}
for s in ['runsdsigma8_m2', 'runsdsigma8_m', 'runsdsigma8_p', 'runsdsigma8_p2', 'runsdom_m2', 'runsdom_p2']:
    SIMS[s] = (f'{G}/derivatives/{s}/run000', f'{DENS}/{s}_run000_delta_1024.npy')
B_GRID = [0.6, 0.8, 1.1, 1.4, 1.7, 2.0]
S_GRID = [0.3, 0.8]
SCF = {'DESY6': 'SC_v2_DES_nside1024_sim1.json', 'NGC': 'SC_v2_NGC_nside1024_sim1.json',
       'SGC': 'SC_v2_SGC_nside1024_sim1.json'}

sample = sys.argv[1]
rot = 0
cache = [dict(np.load(f'{CACHE}/{sample}_bin{t}_rot{rot}.npz')) for t in range(4)]
sc = load_SC_calibration(f'{DD}/{SCF[sample]}') if sample in SCF else None
nzd = np.load(f'{DD}/nz_{sample}.npy', allow_pickle=True).item()
if sample == 'BFD':
    need = np.unique(np.concatenate([c['pair_sim'] for c in cache]))
else:
    need = np.unique(np.concatenate([c['idx'] for c in cache]))


def bin_D(Dneed, t):
    """D on the mask pixels of bin t (BFD: object-averaged simulation -> catalogue pixels)."""
    c = cache[t]
    if sample != 'BFD':
        return Dneed[np.searchsorted(need, c['idx'])]
    v = Dneed[np.searchsorted(need, c['pair_sim'])]
    num = np.bincount(c['pair_cat'], weights=v * c['pair_cnt'], minlength=12 * 1024 ** 2)
    den = np.bincount(c['pair_cat'], weights=c['pair_cnt'], minlength=12 * 1024 ** 2)
    return num[c['idx']] / den[c['idx']]


def slope(x, y):
    x = x - x.mean()
    return float(np.sum(x * (y - y.mean())) / np.sum(x * x))


rows = []
t0 = time.time()
for name, (path, dpath) in SIMS.items():
    pars, _ = read_sims_params(path + '/')
    info = recover_shell_info(path + '/z_values.txt', max_z=49)
    _, shells, steps, zeff, ngal = apply_nz_shifts_and_build_shells(
        z_rebinned=nzd['z_rebinned'], nz_all=nzd['nz_rebinned'], dz_values=[0, 0, 0, 0], shells_info=info)
    ngal, zeff = np.asarray(ngal), np.asarray(zeff)
    dens = np.load(dpath, mmap_mode='r')
    dsub = np.array([np.asarray(dens[i][need], dtype=float) if np.any(ngal[:, i]) else np.zeros(len(need))
                     for i in range(len(dens))])
    print(name, 'sigma8', pars['sigma_8'], 'density loaded', time.time() - t0, flush=True)
    for b in B_GRID:
        for s in S_GRID:
            Dall = scnu.density_modulation(dsub, ngal, zeff, [b] * 4, [s] * 4, np.arange(len(need)))
            coef = scnu.sc_coefficients(sc, [min(b, 1.7)] * 4, [s] * 4) if sc is not None else None
            for t in range(4):
                c = cache[t]
                D = bin_D(Dall[t], t)
                r = scnu.modulation(D, c['lam'])
                m1, m2 = c['m1'], c['m2']
                row = dict(sim=name, sigma8=float(pars['sigma_8']), Om=float(pars['Omega_m']), sample=sample,
                           b=b, s=s, bin=t, npix=int(len(m1)), D_std=float(D.std()),
                           frac_D_le0=float(np.mean(D <= 0)), frac_D_lt01=float(np.mean(D < 0.1)),
                           mean_r=float(np.mean(r)))
                FB, info_B = scnu.norm_B(r, m1)
                row['B'] = dict(info_B, ratios=scnu.moment_ratios(FB, r, m1, m2))
                if sc is not None:
                    cvA, BA, AA = coef[t]
                    e2, e4 = scnu.expected_A(r, m1, m2, cvA, BA, AA)
                    row['A'] = dict(corr_variance=float(cvA), coeff_kurtosis=float(BA), A_corr=float(AA),
                                    ratios=(float(e2 / m1.sum()), float(e4 / m2.sum())),
                                    extrapolated=bool(b > 1.7 or b < 0.8))
                else:
                    row['A'] = dict(row['B'], same_as_B=True)
                good = r > 0
                lr = np.log(r[good])
                for kind in ('data', 'sc', 'total'):
                    F2, info_C = scnu.norm_C(r, m1, m2, kind)
                    mod = F2 * r
                    info_C['ratios'] = scnu.moment_ratios(F2, r, m1, m2)
                    # how much of the simulated modulation survives: slope of log(F^2 r) on log r (1 = kept)
                    info_C['mod_slope'] = slope(lr, np.log(mod[good]))
                    info_C['rms_dlogF2'] = float(np.std(np.log(F2)))
                    row['C_' + kind] = info_C
                rows.append(row)
        print(name, 'b', b, 'done', time.time() - t0, flush=True)
    del dens, dsub
json.dump(rows, open(f'{OUT}/analytic_{sample}.json', 'w'))
print('done', time.time() - t0)
