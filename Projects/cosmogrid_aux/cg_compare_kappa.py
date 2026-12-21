#!/usr/bin/env python3
"""Summarise the noiseless-kappa validation (cg_kappa_validation.py outputs).

Groups: CG fiducial (cosmo_fiducial run_0000-0005), CG near-Gower (grid cosmo_172798, 7 runs), Gower Fiducial big
(1-8), CG benchmarks fiducial_bench / particle_count (2048^3) / box_size (2250 Mpc/h), seeds 2-6 paired.
Outputs (reports/compatibility/): kappa_cl_ratios.png, kappa_benchmarks.png, kappa_hos.png, compatibility.json with
  * R = C_sim / (C_Limber,Mead x pixwin^2) per bin, mean +- error of the mean per l range;
  * CG / Gower double ratios R_CG / R_Gower per l range (theory-normalised, so cosmology differences cancel to the
    accuracy of HMcode's cosmology dependence);
  * benchmark ratios (paired seeds) particle_count / fiducial_bench, box_size / fiducial_bench;
  * HOS: variance ratio to theory variance, S3, S4, peak counts (nu > 0..4), CG vs Gower differences in units of the
    combined error of the mean; S3 also rescaled by (Omega_m ratio)^1 (tree-level S3 ~ 1/Omega_m) to remove the
    first-order cosmology dependence;
  * kappa shot-noise fraction of the CosmoGrid shells at l = 1000, 2000 (and Gower estimate from particle density).
"""
import glob
import json
from pathlib import Path

import healpy as hp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
IN = Path('/pscratch/sd/m/mgatti/cosmogrid_aux/v0_pilot/kappa_validation')
OUT = HERE/'reports'/'compatibility'
LR = [(30, 100), (100, 300), (300, 1000), (1000, 2000)]
GROUPS = {'CG fiducial': 'fiducial__cosmo_fiducial__run_*', 'CG near-Gower (cosmo_172798)': 'grid__cosmo_172798__run_*',
          'Gower Fiducial big': 'gower__Fiducial__*_big', 'CG bench fiducial': 'benchmarks__fiducial_bench__run_*',
          'CG bench particle_count': 'benchmarks__particle_count__run_*', 'CG bench box_size': 'benchmarks__box_size__run_*',
          # Omega_m ~ 0.26 grid points (low-l excess follow-up, 2026-12-20)
          'CG grid Om0.267 (cosmo_168548)': 'grid__cosmo_168548__run_*',
          'CG grid Om0.257 (cosmo_162875)': 'grid__cosmo_162875__run_*',
          'CG grid Om0.265 (cosmo_055012)': 'grid__cosmo_055012__run_*',
          # fiducial-suite derivative set, same seeds as cosmo_fiducial runs (follow-up 2, 2026-12-20)
          'CG fiducial-suite s8_p': 'fiducial__cosmo_delta_s8_p__run_*'}


def load(pattern):
    out = []
    for f in sorted(glob.glob(str(IN/f'{pattern}.npz'))):
        d = np.load(f)
        out.append(dict(d=d, name=Path(f).stem, sp=json.loads(str(d['sims_parameters']))))
    return out


def ratio(entry):
    d = entry['d']
    cl, th, pw = d['cl'], d['cl_theory'], d['pixwin']
    return cl/(th*pw[None, :len(th[0])]**2)


def lbin(x, lo, hi):
    return x[..., lo:hi + 1].mean(-1)


def summary(group):
    R = np.array([ratio(e) for e in group])               # (n, bins, l)
    n = len(R)
    m = R.mean(0)
    s = R.std(0, ddof=1)/np.sqrt(n) if n > 1 else np.zeros_like(m)
    return R, m, s


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    G = {k: load(p) for k, p in GROUPS.items()}
    res = {'n_runs': {k: len(v) for k, v in G.items()}}
    ell = np.arange(2049)
    # --- C_ell ratios to theory ---------------------------------------------------------------
    fig, axes = plt.subplots(1, 4, figsize=(18, 4), sharey=True)
    S = {}
    for k, g in G.items():
        if not g:
            continue
        R, m, s = summary(g)
        S[k] = R
        res.setdefault('R_theory', {})[k] = {f'{lo}-{hi}': [float(lbin(m[b], lo, hi)) for b in range(4)] for lo, hi in LR}
        res.setdefault('R_theory_err', {})[k] = {f'{lo}-{hi}': [float(np.std(lbin(R[:, b], lo, hi), ddof=1)/np.sqrt(len(R))) if len(R) > 1 else 0.0 for b in range(4)] for lo, hi in LR}
        lb = np.unique(np.geomspace(10, 2048, 40).astype(int))
        for b in range(4):
            mb = np.array([m[b, lb[i]:lb[i + 1]].mean() for i in range(len(lb) - 1)])
            axes[b].semilogx(lb[:-1], mb, label=f'{k} ({len(g)})')
    for b in range(4):
        axes[b].axhline(1, color='k', lw=0.5)
        axes[b].set_ylim(0.8, 1.2)
        axes[b].set_title(f'DES Y6 bin {b + 1}')
        axes[b].set_xlabel(r'$\ell$')
    axes[0].set_ylabel(r'$C_\ell^{\kappa\kappa}/(C_\ell^{\rm Limber,Mead}\,p_\ell^2)$')
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT/'kappa_cl_ratios.png', dpi=110)
    plt.close(fig)
    # double ratios CG / Gower, with error of the mean of both
    def dr(a, b):
        out = {}
        for lo, hi in LR:
            A, B = lbin(S[a], lo, hi), lbin(S[b], lo, hi)             # (n, bins)
            r = A.mean(0)/B.mean(0)
            e = r*np.sqrt((A.std(0, ddof=1)/np.sqrt(len(A))/A.mean(0))**2 + (B.std(0, ddof=1)/np.sqrt(len(B))/B.mean(0))**2)
            out[f'{lo}-{hi}'] = dict(ratio=[float(x) for x in r], err=[float(x) for x in e])
        return out
    if 'Gower Fiducial big' in S:
        for a in ('CG near-Gower (cosmo_172798)', 'CG fiducial'):
            if a in S:
                res.setdefault('double_ratio_vs_gower', {})[a] = dr(a, 'Gower Fiducial big')
    # paired benchmark ratios
    def paired(a, b):
        A, B = S[a], S[b]
        n = min(len(A), len(B))
        r = A[:n]/B[:n]
        out = {}
        for lo, hi in LR:
            x = lbin(r, lo, hi)
            out[f'{lo}-{hi}'] = dict(ratio=[float(v) for v in x.mean(0)],
                                     err=[float(v) for v in x.std(0, ddof=1)/np.sqrt(n)])
        return r, out
    if 'CG fiducial-suite s8_p' in S and 'CG fiducial' in S:      # paired seeds: (C/T)_s8p / (C/T)_fid
        res['derivative_s8_p_over_fiducial_paired'] = paired('CG fiducial-suite s8_p', 'CG fiducial')[1]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4), sharey=True)
    for a in ('CG bench particle_count', 'CG bench box_size'):
        if a in S and 'CG bench fiducial' in S:
            r, out = paired(a, 'CG bench fiducial')
            res.setdefault('benchmark_ratios', {})[a + ' / fiducial_bench'] = out
            lb = np.unique(np.geomspace(10, 2048, 40).astype(int))
            for b in range(4):
                mb = np.array([r[:, b, lb[i]:lb[i + 1]].mean() for i in range(len(lb) - 1)])
                axes[b].semilogx(lb[:-1], mb, label=a.replace('CG bench ', '') + ' / fiducial_bench')
    for b in range(4):
        axes[b].axhline(1, color='k', lw=0.5)
        axes[b].set_ylim(0.85, 1.15)
        axes[b].set_title(f'DES Y6 bin {b + 1}')
        axes[b].set_xlabel(r'$\ell$')
    axes[-1].legend(fontsize=8)
    axes[0].set_ylabel('C_ell ratio (paired seeds)')
    fig.tight_layout()
    fig.savefig(OUT/'kappa_benchmarks.png', dpi=110)
    plt.close(fig)
    # --- higher-order statistics ------------------------------------------------------------------
    hos = {}
    for k, g in G.items():
        if not g:
            continue
        for f in (5, 10, 20):
            for b in range(4):
                for q in ('var', 'S3', 'S4', 'peaks'):
                    v = np.array([e['d'][f'hos_b{b}_f{f}_{q}'] for e in g])
                    hos.setdefault(k, {}).setdefault(f'f{f}', {}).setdefault(f'b{b}', {})[q] = (v.mean(0), v.std(0, ddof=1)/np.sqrt(len(v)) if len(v) > 1 else 0*v.mean(0))
        # theory variance with the same Gaussian smoothing (Limber Mead x pixwin^2)
        th = g[0]['d']['cl_theory']
        pw = g[0]['d']['pixwin'][:th.shape[1]]
        for f in (5, 10, 20):
            bl = hp.gauss_beam(np.radians(f/60), lmax=th.shape[1] - 1)
            for b in range(4):
                vth = np.sum((2*ell[:th.shape[1]] + 1)/(4*np.pi)*th[b]*pw**2*bl**2)
                hos[k][f'f{f}'][f'b{b}']['var_over_theory'] = (hos[k][f'f{f}'][f'b{b}']['var'][0]/vth,
                                                                hos[k][f'f{f}'][f'b{b}']['var'][1]/vth)
    om = {k: g[0]['sp']['Omega_m'] for k, g in G.items() if g}
    res['Omega_m'] = om
    comp = {}
    ref = 'Gower Fiducial big'
    for a in ('CG near-Gower (cosmo_172798)', 'CG fiducial'):
        if a not in hos or ref not in hos:
            continue
        for f in ('f5', 'f10', 'f20'):
            for b in range(4):
                A, B = hos[a][f][f'b{b}'], hos[ref][f][f'b{b}']
                e = {}
                for q in ('var_over_theory', 'S3', 'S4'):
                    ma, sa = A[q]
                    mb, sb = B[q]
                    e[q] = dict(cg=float(ma), gower=float(mb), ratio=float(ma/mb),
                                nsigma=float((ma - mb)/np.hypot(sa, sb)) if np.hypot(sa, sb) > 0 else None)
                e['S3_omega_scaled_ratio'] = float(A['S3'][0]*om[a]/(B['S3'][0]*om[ref]))
                pa, pb = A['peaks'], B['peaks']
                e['peaks_ratio_nu>0,1,2,3,4'] = [float(x) for x in pa[0]/pb[0]]
                comp.setdefault(a, {}).setdefault(f, {})[f'b{b}'] = e
    res['hos_vs_gower'] = comp
    bcomp = {}
    for a in ('CG bench particle_count', 'CG bench box_size'):
        if a in hos and 'CG bench fiducial' in hos:
            for f in ('f5', 'f10', 'f20'):
                for b in range(4):
                    A, B = hos[a][f][f'b{b}'], hos['CG bench fiducial'][f][f'b{b}']
                    bcomp.setdefault(a, {}).setdefault(f, {})[f'b{b}'] = {
                        q: float(A[q][0]/B[q][0]) for q in ('var', 'S3', 'S4')}
                    bcomp[a][f][f'b{b}']['peaks_ratio'] = [float(x) for x in A['peaks'][0]/B['peaks'][0]]
    res['hos_benchmarks'] = bcomp
    # HOS plot: S3, S4 per bin at 10 arcmin
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for i, q in enumerate(('var_over_theory', 'S3', 'S4')):
        for j, k in enumerate(hos):
            m = [hos[k]['f10'][f'b{b}'][q][0] for b in range(4)]
            s = [hos[k]['f10'][f'b{b}'][q][1] for b in range(4)]
            axes[i].errorbar(np.arange(4) + 0.08*j, m, s, fmt='o', label=k)
        axes[i].set_title(q + ' (FWHM 10 arcmin)')
        axes[i].set_xticks(range(4))
        axes[i].set_xticklabels([f'bin {b + 1}' for b in range(4)])
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT/'kappa_hos.png', dpi=110)
    plt.close(fig)
    # shot noise
    sn = {}
    for k, g in G.items():
        for e in g:
            if 'shot_noise_cl' in e['d'].files:
                c = e['d']['cl']
                sn.setdefault(k, []).append([[float(e['d']['shot_noise_cl'][b]/c[b, l].mean()) for l in (slice(950, 1050), slice(1900, 2000))]
                                             for b in range(4)])
    res['shot_noise_fraction_l1000_l2000'] = {k: np.mean(v, 0).tolist() for k, v in sn.items()}
    (OUT/'compatibility.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k not in ('hos_vs_gower', 'hos_benchmarks')}, indent=1)[:6000])


if __name__ == '__main__':
    main()
