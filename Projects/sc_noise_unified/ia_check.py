"""Halo IA x unified SC normalisation (DES Y6 mdet, Gower St Fiducial/1_big, rotation 0).

Order tested: SC modulation -> global normalisation (A, B or C 'data', on the pure noise budget) -> halo-IA self-term
subtraction with the local cap (alpha = 1, per-pixel realised self term, I/D), exactly as make_WL_sample.
Per bin and IA case: capped-pixel fraction, IA share of the white budget, conservation of the expected total white
variance, coherent IA power removed by the cap, and (Monte Carlo, white IA from randomly oriented marks) the pixel
4th moment of noise + white IA relative to the catalogue target.
usage: ia_check.py  -> OUT/ia_check_DESY6.json"""
import json
import sys
import time

import healpy as hp
import numpy as np

sys.path.insert(0, '/pscratch/sd/m/mgatti/lfm_push_20261205')
sys.path.insert(0, '/global/u2/m/mgatti/LSS_forward_model/Projects/sc_noise_unified')
from LSS_forward_model.cosmology import recover_shell_info, read_sims_params
from LSS_forward_model.maps import apply_nz_shifts_and_build_shells, convert_to_pix_coord, rotate_and_rebin
from LSS_forward_model.source_clustering import load_SC_calibration, fracdet_map
from LSS_forward_model.halo_ia import build_IA_halo_sources_from_catalog, make_halo_IA_numerator
import scnu

NSIDE = 1024
NPIX = hp.nside2npix(NSIDE)
SIM = '/global/cfs/cdirs/m5099/GowerSt2/Fiducial/1_big'
HCAT = '/pscratch/sd/m/mgatti/source_clustering_v2/halo_ia/halo_catalog_ia_z2_m12_Fiducial_1_big.parquet'
CACHE = '/pscratch/sd/m/mgatti/sc_noise_unified/cache'
OUT = '/global/cfs/cdirs/m5099/des_decade_run_outputs/sc_noise_unified/v1'
DD = '/pscratch/sd/m/mgatti/lfm_push_20261205/Projects/des_decade_run/data'
sample = 'DESY6'
POP = dict(f_c=0.7, f_sat=0.8, sigma_logM=0.2, alpha=1.0)          # f_c at the prior edge: largest self term
MARKS = {'strong': dict(a_c=0.5, eta_c=-5.0, A_s=0.05, eta_s=0.0),
         'fiducial': dict(a_c=0.17, eta_c=-3.0, A_s=0.01, eta_s=0.0)}
BS = [(1.25, 0.55), (1.7, 0.8)]
t0 = time.time()

cats = np.load(f'/global/cfs/cdirs/m5099/des_decade_run_inputs/cat_{sample}.npy', allow_pickle=True).item()
cache = [dict(np.load(f'{CACHE}/{sample}_bin{t}_rot0.npz')) for t in range(4)]
sc = load_SC_calibration(f'{DD}/SC_v2_DES_nside1024_sim1.json')
pars, cosmo_bundle = read_sims_params(SIM + '/')
pars.update(rot=0, delta_rot=0)
info = recover_shell_info(SIM + '/z_values.txt', max_z=49)
nzd = np.load(f'{DD}/nz_DESY6.npy', allow_pickle=True).item()
nz_shifted, shells, steps, zeff, ngal = apply_nz_shifts_and_build_shells(
    z_rebinned=nzd['z_rebinned'], nz_all=nzd['nz_rebinned'], dz_values=[0, 0, 0, 0], shells_info=info)
ngal, zeff = np.asarray(ngal), np.asarray(zeff)
density = np.load(SIM + '/delta_1024.npy')
bin_counts = np.array([len(cats[t]['e1']) for t in range(4)])
fsky = fracdet_map(cats, NSIDE).mean()
nz_total = np.sum(bin_counts[:, None] * np.asarray(nz_shifted), axis=0)
footprint = np.zeros(NPIX, bool)
for t in range(4):
    footprint[cache[t]['idx']] = True
objs = build_IA_halo_sources_from_catalog(
    path_halo_cat=HCAT, sims_parameters=pars, halo_catalog_log10mass_cut=12.0,
    total_number_counts=bin_counts.sum() / fsky, nz_redshift=nzd['z_rebinned'], nz=nz_total, shells_info=info,
    model_parameters={'population': POP, 'ia': {}}, cosmo_bundle=cosmo_bundle, seed=913603, virtual_halos=True,
    show_progress=False, footprint=footprint, nproc=32)
print('population built', time.time() - t0, flush=True)
pix_t = [rotate_and_rebin(convert_to_pix_coord(cats[t]['ra'], cats[t]['dec'], nside=2 * NSIDE), NSIDE, 0, delta_=0)
         for t in range(4)]


def noise(t, rng):
    c = cats[t]
    th = rng.random(len(c['e1'])) * 2 * np.pi
    w = np.asarray(c['w'], float)
    e1 = c['e1'] * np.cos(th) + c['e2'] * np.sin(th)
    e2 = -c['e1'] * np.sin(th) + c['e2'] * np.cos(th)
    W = np.bincount(pix_t[t], weights=w, minlength=NPIX)
    idx = cache[t]['idx']
    return (np.bincount(pix_t[t], weights=w * e1, minlength=NPIX)[idx] / W[idx],
            np.bincount(pix_t[t], weights=w * e2, minlength=NPIX)[idx] / W[idx])


res = []
for mname, mk in MARKS.items():
    ia = dict(A_c=mk['a_c'] / POP['f_c'], eta_c=mk['eta_c'], b_c=0.0, A_s=mk['A_s'], eta_s=mk['eta_s'], b_s=0.0)
    mp = {'ia': ia, 'population': POP}
    num = make_halo_IA_numerator(objs, mp, density, ngal, NSIDE, bin_counts=bin_counts, seed=0)
    whites = [make_halo_IA_numerator(objs, mp, density, ngal, NSIDE, bin_counts=bin_counts, seed=0,
                                     random_orientation=True, orientation_seed=500 + k)['numerator'] for k in range(2)]
    print(mname, 'numerators', time.time() - t0, flush=True)
    for (b, s) in BS:
        coef = scnu.sc_coefficients(sc, [b] * 4, [s] * 4)
        for t in range(4):
            c = cache[t]
            idx, m1, m2 = c['idx'], c['m1'], c['m2']
            D = scnu.density_modulation(density, ngal, zeff, [b] * 4, [s] * 4, idx)[t]
            r = scnu.modulation(D, c['lam'])
            invD = 1.0 / np.maximum(D, 1e-3)
            var_IA = 0.5 * num['numerator_sq'][t][idx] * invD ** 2
            I_coh = num['numerator'][t][idx] * invD
            FB, _ = scnu.norm_B(r, m1)
            FC, iC = scnu.norm_C(r, m1, m2, 'data')
            cvA, BA, AA = coef[t]
            FA = (1 + BA * m1) / (AA * cvA)                 # A with var_ at its expectation (for the budget)
            for cname, F2 in (('A', FA), ('B', FB), ('Cd', FC)):
                var_noise = 0.5 * F2 * r * m1
                cap = np.ones(len(idx))
                capped = (var_IA > 0) & (var_IA > var_noise)
                cap[capped] = np.sqrt(var_noise[capped] / var_IA[capped])
                ok = var_noise > 0
                ratio = np.zeros(len(idx))
                ratio[ok] = cap[ok] ** 2 * var_IA[ok] / var_noise[ok]
                ratio[ok & capped] = 1.0
                G2 = np.clip(1 - ratio, 0, 1)
                total_white = np.sum(G2 * F2 * r * m1 + 2 * cap ** 2 * var_IA)
                row = dict(marks=mname, b=b, s=s, bin=t, config=cname,
                           frac_capped=float(np.mean(capped)), frac_ratio_gt_0p5=float(np.mean(ratio > 0.5)),
                           ia_share_white=float(np.sum(2 * cap ** 2 * var_IA) / np.sum(F2 * r * m1)),
                           total_white_over_budget=float(total_white / np.sum(F2 * r * m1)),
                           budget_over_data=float(np.sum(F2 * r * m1) / np.sum(m1)),
                           coh_power_kept=float(np.sum(cap ** 2 * np.abs(I_coh) ** 2) / np.sum(np.abs(I_coh) ** 2)),
                           G2_mean=float(G2.mean()))
                mx2 = []
                for k in range(2):
                    n1, n2 = noise(t, np.random.default_rng(100 * t + k))
                    a = np.sqrt(F2 * r * G2)
                    Iw = whites[k][t][idx] * invD * cap
                    e1, e2 = a * n1 + Iw.real, a * n2 + Iw.imag
                    x = e1 * e1 + e2 * e2
                    xn = (np.sqrt(F2 * r) * n1) ** 2 + (np.sqrt(F2 * r) * n2) ** 2
                    mx2.append([float(np.mean(x) / np.mean(m1)), float(np.mean(x * x) / np.mean(m2)),
                                float(np.mean(xn) / np.mean(m1)), float(np.mean(xn * xn) / np.mean(m2))])
                row['mc_2nd_4th_with_ia_and_noise_only'] = np.mean(mx2, axis=0).tolist()
                res.append(row)
                print(row, flush=True)
json.dump(dict(population=POP, marks=MARKS, rows=res), open(f'{OUT}/ia_check_{sample}.json', 'w'))
print('done', time.time() - t0)
