"""C2 test: what does matching the 12' smoothed noise-variance heterogeneity take?  F^2 = c g^gamma with g the
data variance field m1 smoothed (Gaussian FWHM 12'); gamma solves het12(F^2 r m1) = het12(m1). Fiducial/1_big."""
import sys, json
import numpy as np, healpy as hp
from scipy.optimize import brentq
sys.path.insert(0, '/pscratch/sd/m/mgatti/lfm_push_20261205'); sys.path.insert(0, '/global/u2/m/mgatti/LSS_forward_model/Projects/sc_noise_unified')
from LSS_forward_model.cosmology import recover_shell_info
from LSS_forward_model.maps import apply_nz_shifts_and_build_shells
import scnu
SIM = '/global/cfs/cdirs/m5099/GowerSt2/Fiducial/1_big'
DD = '/pscratch/sd/m/mgatti/lfm_push_20261205/Projects/des_decade_run/data'
NPIX = 12 * 1024 ** 2
out = []
info = recover_shell_info(SIM + '/z_values.txt', max_z=49)
dens = np.load(SIM + '/delta_1024.npy', mmap_mode='r')
for smp in ['DESY6', 'NGC']:
    nzd = np.load(f'{DD}/nz_{smp}.npy', allow_pickle=True).item()
    _, _, _, zeff, ngal = apply_nz_shifts_and_build_shells(z_rebinned=nzd['z_rebinned'], nz_all=nzd['nz_rebinned'], dz_values=[0]*4, shells_info=info)
    ngal, zeff = np.asarray(ngal), np.asarray(zeff)
    for t in (0, 1):
        c = dict(np.load(f'/pscratch/sd/m/mgatti/sc_noise_unified/cache/{smp}_bin{t}_rot0.npz'))
        idx, m1, m2 = c['idx'], c['m1'], c['m2']
        dsub = np.array([np.asarray(dens[i][idx], float) if ngal[t, i] else np.zeros(len(idx)) for i in range(len(dens))])
        def sm(v):
            m = np.zeros(NPIX); m[idx] = v; w = np.zeros(NPIX); w[idx] = 1
            return hp.smoothing(m, fwhm=np.radians(12/60), lmax=2048)[idx] / np.clip(hp.smoothing(w, fwhm=np.radians(12/60), lmax=2048)[idx], 1e-3, None)
        het = lambda v: float(np.var(sm(v)) / np.mean(sm(v)) ** 2)
        g = sm(m1); lg = np.log(g / np.exp(np.mean(np.log(g))))
        h_data = het(m1)
        for b, s in ((1.25, 0.55), (1.7, 0.8)):
            D = scnu.density_modulation(dsub, ngal, zeff, [b]*4, [s]*4, np.arange(len(idx)))[t]
            r = scnu.modulation(D, c['lam'])
            def f(gm):
                F2 = np.exp(gm * lg); F2 *= m1.sum() / np.sum(F2 * r * m1)
                return het(F2 * r * m1) - h_data
            e0 = f(0.0)
            try:
                gm = brentq(f, -1.5, 0.0, xtol=1e-3)
            except ValueError:
                gm = float('nan')
            F2 = np.exp(gm * lg); F2 *= m1.sum() / np.sum(F2 * r * m1)
            row = dict(sample=smp, bin=t, b=b, s=s, het12_data=h_data, het12_B_excess=e0, gamma=gm,
                       F2_p01=float(np.quantile(F2, 0.01)), F2_p99=float(np.quantile(F2, 0.99)),
                       pixel_4th_ratio=float(np.sum(F2**2*r*r*m2)/np.sum(m2)),
                       frac_data_large_scale_pattern_removed=float(-gm))
            print(row, flush=True); out.append(row)
json.dump(out, open('/global/cfs/cdirs/m5099/des_decade_run_outputs/sc_noise_unified/v1/c2_test.json', 'w'))
