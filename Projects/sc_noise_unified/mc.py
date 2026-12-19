"""Monte Carlo validation of the unified SC noise normalisation (Gower St Fiducial/1_big, rotation 0).

For (b, s) in {(0.8, 0.3), (1.25, 0.55), (1.7, 0.8)} and NR independent random rotations of the catalogue
(identical seeds across configurations), per bin:
  ref  rotated observed noise n_ref (the data noise budget)
  A    historical  (mdet/DECADE: F^2 = (1 + B|n_var|^2)/(A cv(b,s)), n_var a third rotation; BFD = count path = B)
  B    F^2 = 1/c_v (analytic, per realisation)
  Cd   C, feature 'data';  Cs   C, feature 'sc'
mock noise = F sqrt(r) n_mock (n_mock an independent rotation).  Measured: pixel moments of x = e1^2+e2^2 vs the
analytic expectation, tails/PDF of e/sigma, production-like KS E-mode (50<=l<=2000) top-hat 3/12/48' variance,
skewness, kurtosis; spatial correlations of the expected noise-variance modulation with D and a Born kappa proxy.
DESY6 only: exact reproduction of make_WL_sample's e1n (config A) from the same angles.
usage: mc.py SAMPLE NR  -> OUT/mc_SAMPLE.json"""
import copy
import json
import sys
import time
from multiprocessing import Pool

import healpy as hp
import numpy as np

sys.path.insert(0, '/pscratch/sd/m/mgatti/lfm_push_20261205')
sys.path.insert(0, '/global/u2/m/mgatti/LSS_forward_model/Projects/sc_noise_unified')
from LSS_forward_model.cosmology import recover_shell_info, read_sims_params
from LSS_forward_model.maps import apply_nz_shifts_and_build_shells, convert_to_pix_coord, rotate_and_rebin
from LSS_forward_model.source_clustering import load_SC_calibration
from LSS_forward_model.bfd_utils import make_bfd_map_count
import scnu

NSIDE = 1024
NPIX = hp.nside2npix(NSIDE)
STAGE = '/global/cfs/cdirs/m5099/des_decade_run_inputs'
SIM = '/global/cfs/cdirs/m5099/GowerSt2/Fiducial/1_big'
CACHE = '/pscratch/sd/m/mgatti/sc_noise_unified/cache'
OUT = '/global/cfs/cdirs/m5099/des_decade_run_outputs/sc_noise_unified/v1'
DD = '/pscratch/sd/m/mgatti/lfm_push_20261205/Projects/des_decade_run/data'
SCF = {'DESY6': 'SC_v2_DES_nside1024_sim1.json', 'NGC': 'SC_v2_NGC_nside1024_sim1.json',
       'SGC': 'SC_v2_SGC_nside1024_sim1.json'}
BS = [(0.8, 0.3), (1.25, 0.55), (1.7, 0.8)]
SCALES = [3, 12, 48]
EDGES = np.linspace(-12, 12, 97)
sample, NR = sys.argv[1], int(sys.argv[2])
is_bfd = sample == 'BFD'
t0 = time.time()

cats = np.load(f'{STAGE}/cat_BFD_N3.npy' if is_bfd else f'{STAGE}/cat_{sample}.npy', allow_pickle=True).item()
cache = [dict(np.load(f'{CACHE}/{sample}_bin{t}_rot0.npz')) for t in range(4)]
sc = load_SC_calibration(f'{DD}/{SCF[sample]}') if not is_bfd else None
Rbar = None
if is_bfd:
    meta = json.load(open(f'{STAGE}/meta_BFD_N3.json'))
    Rbar = [np.array(meta['bins'][str(t)]['Rbar_code_sign']) for t in range(4)]
pars, cosmo_bundle = read_sims_params(SIM + '/')
info = recover_shell_info(SIM + '/z_values.txt', max_z=49)
nzd = np.load(f'{DD}/nz_{sample}.npy', allow_pickle=True).item()
_, shells, steps, zeff, ngal = apply_nz_shifts_and_build_shells(
    z_rebinned=nzd['z_rebinned'], nz_all=nzd['nz_rebinned'], dz_values=[0, 0, 0, 0], shells_info=info)
ngal, zeff = np.asarray(ngal), np.asarray(zeff)
need = np.unique(np.concatenate([c['pair_sim'] if is_bfd else c['idx'] for c in cache]))
dens = np.load(SIM + '/delta_1024.npy', mmap_mode='r')
dsub = np.array([np.asarray(dens[i][need], dtype=float) if np.any(ngal[:, i]) else np.zeros(len(need))
                 for i in range(len(dens))])

# Born convergence proxy per bin (signal, for the spatial correlations only)
h = pars['h']
chi_f, chi_n = np.asarray(info['cmd_far']), np.asarray(info['cmd_near'])
chi = (0.5 * (chi_f + chi_n))[::-1]
dchi = (chi_f - chi_n)[::-1]
zmid = np.asarray(info['mean_z'])[::-1]
pref = 1.5 * pars['Omega_m'] * (100 * h / 299792.458) ** 2
kappa_need = np.zeros((4, len(need)))
nsh = min(len(dsub), len(chi))
for t in range(4):
    for i in range(nsh):
        if zmid[i] > 3.5:
            continue
        q = np.sum(ngal[t, i + 1:nsh] * np.clip(chi[i + 1:nsh] - chi[i], 0, None) / chi[i + 1:nsh])
        kappa_need[t] += pref * chi[i] * (1 + zmid[i]) * q * dchi[i] * dsub[i]
print('fields ready', time.time() - t0, flush=True)


def to_bin(values_need, t):
    c = cache[t]
    if not is_bfd:
        return values_need[np.searchsorted(need, c['idx'])]
    v = values_need[np.searchsorted(need, c['pair_sim'])]
    num = np.bincount(c['pair_cat'], weights=v * c['pair_cnt'], minlength=NPIX)
    den = np.bincount(c['pair_cat'], weights=c['pair_cnt'], minlength=NPIX)
    return num[c['idx']] / den[c['idx']]


def pix_of(t):
    c = cats[t]
    return rotate_and_rebin(convert_to_pix_coord(c['ra'], c['dec'], nside=2 * NSIDE), NSIDE, 0, delta_=0)


def rotated_noise(t, pix, theta):
    """mdet/DECADE pixel noise sum w e_rot / sum w for the angles theta (as lensing.apply_random_rotation)."""
    c = cats[t]
    w = np.asarray(c['w'], float)
    co, si = np.cos(theta), np.sin(theta)
    e1 = c['e1'] * co + c['e2'] * si
    e2 = -c['e1'] * si + c['e2'] * co
    W = np.bincount(pix, weights=w, minlength=NPIX)
    idx = cache[t]['idx']
    return (np.bincount(pix, weights=w * e1, minlength=NPIX)[idx] / W[idx],
            np.bincount(pix, weights=w * e2, minlength=NPIX)[idx] / W[idx])


def bfd_noise(t, seed):
    e1, e2, n, mask, V = make_bfd_map_count(cats[t], Rbar[t], nside=NSIDE, random_rotate=True,
                                            rng=np.random.default_rng(seed))
    idx = cache[t]['idx']
    return e1[idx], e2[idx], V[idx]


def gsmooth(vals, idx, fwhm_arcmin):
    m = np.zeros(NPIX)
    m[idx] = vals
    w = np.zeros(NPIX)
    w[idx] = 1.
    sm = hp.smoothing(m, fwhm=np.radians(fwhm_arcmin / 60.), lmax=2048)
    sw = hp.smoothing(w, fwhm=np.radians(fwhm_arcmin / 60.), lmax=2048)
    return sm[idx] / np.clip(sw[idx], 1e-3, None)


def corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))


def run_bin(t):
    c = cache[t]
    idx, m1, m2 = c['idx'], c['m1'], c['m2']
    pix = None if is_bfd else pix_of(t)
    out = {'bin': t, 'npix': int(len(idx)), 'cases': []}
    kap = to_bin(kappa_need[t], t)
    for (b, s) in BS:
        D = to_bin(scnu.density_modulation(dsub, ngal, zeff, [b] * 4, [s] * 4, np.arange(len(need)))[t], t)
        r = scnu.modulation(D, c['lam'])
        FB, iB = scnu.norm_B(r, m1)
        FCd, iCd = scnu.norm_C(r, m1, m2, 'data')
        FCs, iCs = scnu.norm_C(r, m1, m2, 'sc')
        if not is_bfd:
            cvA, BA, AA = scnu.sc_coefficients(sc, [b] * 4, [s] * 4)[t]
        case = dict(b=b, s=s, cv=iB['cv'], C_data=iCd, C_sc=iCs, real=[])
        if not is_bfd:
            case['A_coeffs'] = [float(cvA), float(BA), float(AA)]
            eA = scnu.expected_A(r, m1, m2, cvA, BA, AA)
            case['A_expected'] = [eA[0] / m1.sum(), eA[1] / m2.sum()]
        case['B_expected'] = scnu.moment_ratios(FB, r, m1, m2)
        case['Cd_expected'] = scnu.moment_ratios(FCd, r, m1, m2)
        case['Cs_expected'] = scnu.moment_ratios(FCs, r, m1, m2)
        case['data_expected'] = [float(m1.mean()), float(m2.mean())]
        # deterministic spatial structure of the modulation (expected variance mock / data)
        good = r > 0
        for name, F2 in (('B', FB), ('Cd', FCd), ('Cs', FCs)):
            mod = F2 * r
            case[f'corr_logmod_logD_{name}'] = corr(np.log(mod[good]), np.log(np.clip(D[good], 1e-6, None)))
            for fw in (12, 48):
                sm_mod = gsmooth(F2 * r * m1, idx, fw) / gsmooth(m1, idx, fw)
                case[f'corr_mod_kappa_{name}_{fw}'] = corr(sm_mod, gsmooth(kap, idx, fw))
                case[f'corr_mod_D_{name}_{fw}'] = corr(sm_mod, gsmooth(D, idx, fw))
                if name == 'B':
                    case[f'het_data_{fw}'] = float(np.var(gsmooth(m1, idx, fw)) / np.mean(gsmooth(m1, idx, fw)) ** 2)
                case[f'het_{name}_{fw}'] = float(np.var(gsmooth(F2 * r * m1, idx, fw)) /
                                                 np.mean(gsmooth(F2 * r * m1, idx, fw)) ** 2)
        for k in range(NR):
            seed = 1000 * (t + 1) + 10 * k + int(10 * b)
            if is_bfd:
                n1, n2, V = bfd_noise(t, seed)
                ref1, ref2, _ = bfd_noise(t, seed + 5000)
                if k == 0:
                    case['V_check'] = float(np.max(np.abs(cache[t]['alpha_kappa'][0] * 2 * V / c['N'] ** 2 / m1 - 1)))
                FA = FB
            else:
                rng = np.random.default_rng(seed)
                N = len(cats[t]['e1'])
                n1, n2 = rotated_noise(t, pix, rng.random(N) * 2 * np.pi)
                ref1, ref2 = rotated_noise(t, pix, rng.random(N) * 2 * np.pi)
                v1, v2 = rotated_noise(t, pix, rng.random(N) * 2 * np.pi)
                FA = (1 + BA * (v1 * v1 + v2 * v2)) / (AA * cvA)
            real = {'ref': scnu.pixel_stats(ref1, ref2, EDGES)}
            fields = {'ref': (ref1, ref2)}
            for name, F2 in (('A', FA), ('B', FB), ('Cd', FCd), ('Cs', FCs)):
                a = np.sqrt(F2 * r)
                fields[name] = (a * n1, a * n2)
                real[name] = scnu.pixel_stats(a * n1, a * n2, EDGES)
            if k < 2:                               # smoothed E-mode statistics on two rotations
                for name, (e1, e2) in fields.items():
                    if is_bfd and name == 'A':
                        continue
                    sm = scnu.smoothed_E(e1, e2, idx, NSIDE, SCALES)
                    real[name]['E'] = {str(sc_): scnu.map_stats(v) for sc_, v in sm.items()}
            case['real'].append(real)
            print(sample, 'bin', t, 'b', b, 'rot', k, time.time() - t0, flush=True)
        out['cases'].append(case)
    return out


def reproduce_make_WL_sample():
    """Exact check: make_WL_sample's e1n (config A, no IA signal) equals F sqrt(r) n_mock from the same angles."""
    from LSS_forward_model.lensing import make_WL_sample
    b, s = 1.25, 0.55
    zero = np.zeros(NPIX, dtype=complex)
    fields = {'gamma': [[zero]] * len(dens), 'IA_shear': [[zero]] * len(dens),
              'density': [np.zeros(NPIX)] * len(dens)}
    for i in range(len(dens)):
        if np.any(ngal[:, i]):
            d = np.zeros(NPIX)
            d[need] = dsub[i]
            fields['density'][i] = d
    p = copy.deepcopy(pars)
    p.update(rot=0, delta_rot=0, dm=np.ones(4), bias_sc=np.array([b] * 4), bias_sc_slope=np.array([s] * 4),
             A_IA=0., eta_IA=0., A_IA2=0., bias_TA=np.zeros(4))
    np.random.seed(77)
    maps, _ = make_WL_sample(ngal, zeff, cosmo_bundle, p, NSIDE, fields, cats, SC_corrections=sc,
                             IA_model='NLA')
    np.random.seed(77)
    res = []
    coef = scnu.sc_coefficients(sc, [b] * 4, [s] * 4)
    for t in range(4):
        N = len(cats[t]['e1'])
        th1, thr, tha = np.random.random(N) * 2 * np.pi, np.random.random(N) * 2 * np.pi, np.random.random(N) * 2 * np.pi
        pix = pix_of(t)
        idx = cache[t]['idx']
        n1, n2 = rotated_noise(t, pix, th1)
        v1, v2 = rotated_noise(t, pix, thr)
        D = to_bin(scnu.density_modulation(dsub, ngal, zeff, [b] * 4, [s] * 4, np.arange(len(need)))[t], t)
        r = scnu.modulation(D, cache[t]['lam'])
        cvA, BA, AA = coef[t]
        F2 = (1 + BA * (v1 * v1 + v2 * v2)) / (AA * cvA)
        mine = np.sqrt(F2 * r) * n1
        prod = maps[t]['e1n'][idx]
        res.append(dict(bin=t, max_abs_diff=float(np.max(np.abs(mine - prod))), rms_prod=float(np.std(prod)),
                        prod_mask_equal=bool(np.array_equal(np.flatnonzero(maps[t]['e1r_map0_ref'] != 0)[:10],
                                                            idx[:10]))))
    return res


if __name__ == '__main__':
    result = {'sample': sample, 'NR': NR, 'sim': SIM, 'sigma8': float(pars['sigma_8']), 'BS': BS,
              'scales': SCALES, 'edges': EDGES.tolist()}
    if sample == 'DESY6':
        result['reproduction'] = reproduce_make_WL_sample()
        print('reproduction', result['reproduction'], flush=True)
    with Pool(4) as pool:
        result['bins'] = pool.map(run_bin, range(4))
    json.dump(result, open(f'{OUT}/mc_{sample}.json', 'w'))
    print('done', time.time() - t0)
