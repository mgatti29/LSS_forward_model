#!/usr/bin/env python3
"""Baryon response of the CosmoGrid pilot in per-realisation noise units.

For each pilot cosmology c and rotation r the baryonified and gravity-only mocks share N-body field, rotation, shape
noise, SC and nuisance draws, so d_cr = S_bary - S_dmo isolates the baryon effect.  The per-realisation noise is the
scatter at fixed cosmology: sigma = std over (c, r) of S_dmo[c, r] - mean_r S_dmo[c, r] (5 cosmologies x 4 rotations,
15 dof; rotations sample different sky patches of the same field, i.e. shape noise + SC noise + partly independent
cosmic variance).  Reported per statistic group: median and 95th percentile of |mean_r d|/sigma, and the chi2 of the
mean shift per entry, for each cosmology (with its baryon draw).  CPU statistics (frozen v1) for all 5 cosmologies;
GPU dST (4 rotations) and i3PCF (2 rotations) for the fiducial pair only (sigma from its own rotations).
Output: reports/baryonification/baryon_response_noise_units.json
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = Path('/pscratch/sd/m/mgatti/cosmogrid_aux/v0_pilot')
SETS = ['DESY6', 'NGC', 'SGC', 'BFD']
STATS = ['moments', 'peaks', 'minkowski', 'pdf', 'cumulants']
COSMO = ['cosmo_fiducial/run_0000', 'cosmo_172798/run_0', 'cosmo_188195/run_0', 'cosmo_204482/run_0',
         'cosmo_002971/run_0']


def cpu(rel, dmo):
    out = []
    for r in range(4):
        z = np.load(P/'stats_cpu'/(rel + ('_dmo' if dmo else ''))/f'stats_noia_b0_r{r}.npz', allow_pickle=True)
        out.append({(s, t): np.asarray(z[f'{s}/{t}/values'], float) for s in SETS for t in STATS})
    return out


def summarise(d, sig):
    good = sig > 0
    x = np.abs(d.mean(0))[good]/sig[good]
    return dict(median=float(np.median(x)), p95=float(np.percentile(x, 95)), max=float(x.max()),
                frac_gt1=float(np.mean(x > 1)), n=int(good.sum()))


def main():
    res = {'sigma': 'per-realisation scatter at fixed cosmology (rotations), not the Gower ensemble spread'}
    B = {c: cpu(c, False) for c in COSMO}
    D = {c: cpu(c, True) for c in COSMO}
    draws = {}
    for c in COSMO:
        sub = 'fiducial' if 'fiducial' in c else 'grid'
        draws[c] = {k: float(v) for k, v in
                    np.load(P/'mocks'/sub/c/'sys_baryo_0.npy', allow_pickle=True)[1].items()}
    res['draws'] = draws
    for key in B[COSMO[0]][0]:
        dm = np.array([[D[c][r][key] for r in range(4)] for c in COSMO])          # (5, 4, n)
        resid = dm - dm.mean(1, keepdims=True)
        sig = np.sqrt((resid**2).sum((0, 1))/(len(COSMO)*3))
        for c in COSMO:
            d = np.array([B[c][r][key] - D[c][r][key] for r in range(4)])
            res.setdefault('cpu', {}).setdefault(c, {})[f'{key[0]}/{key[1]}'] = summarise(d, sig/np.sqrt(1))
    # GPU, fiducial pair
    g = P/'stats_gpu'/'cosmo_fiducial'
    for kind, pat, rots in (('dst', 'stats_gpu_noia_b0_r{}.npz', 4),
                            ('i3pcf', 'stats_gpu_i3pcf_{}_noia_b0_r{}.npz', 2)):
        for s in (SETS if kind == 'i3pcf' else [None]):
            fb = [np.load(g/'run_0000'/(pat.format(s, r) if s else pat.format(r)), allow_pickle=True)
                  for r in range(rots)]
            fd = [np.load(g/'run_0000_dmo'/(pat.format(s, r) if s else pat.format(r)), allow_pickle=True)
                  for r in range(rots)]
            for k in fb[0].files:
                if not k.endswith('/values') or fb[0][k].dtype.kind not in 'fc':
                    continue
                b = np.array([np.abs(f[k]).ravel() if f[k].dtype.kind == 'c' else f[k].ravel() for f in fb], float)
                d0 = np.array([np.abs(f[k]).ravel() if f[k].dtype.kind == 'c' else f[k].ravel() for f in fd], float)
                sig = d0.std(0, ddof=1)
                res.setdefault('gpu_fiducial', {})[k] = summarise(b - d0, sig)
    # v2 (audit follow-up 2): sigma = scatter across 7 independent N-body runs of cosmo_172798 (gravity-only, fixed
    # rotation index; cg_noise_calibration.py), i.e. the true per-realisation noise of one mock
    sf = P/'noise_calib'/'sigmas.npz'
    if sf.exists():
        S = np.load(sf)
        res['sigma_v2'] = 'scatter across 7 N-body runs of cosmo_172798 (cg_noise_calibration.py), per realisation'
        for key in B[COSMO[0]][0]:
            sig = S[f'{key[0]}/{key[1]}/values|s_run']
            for c in COSMO:
                d = np.array([B[c][r][key] - D[c][r][key] for r in range(4)])
                res.setdefault('cpu_v2', {}).setdefault(c, {})[f'{key[0]}/{key[1]}'] = summarise(d, sig)
        gk = [k for k in S.files if '/dst_complex_' in k and k.endswith('|s_run')]
        if gk:
            fb = [np.load(g/'run_0000'/f'stats_gpu_noia_b0_r{r}.npz', allow_pickle=True) for r in range(4)]
            fd = [np.load(g/'run_0000_dmo'/f'stats_gpu_noia_b0_r{r}.npz', allow_pickle=True) for r in range(4)]
            for k in gk:
                kk = k.split('|')[0]
                b = np.array([np.abs(f[kk]).ravel() for f in fb], float)
                d0 = np.array([np.abs(f[kk]).ravel() for f in fd], float)
                res.setdefault('gpu_fiducial_v2', {})[kk] = summarise(b - d0, S[k])
    # v3 (independent audit 2026-12-20): sigma of EACH cosmology from its OWN 4 gravity-only rotations (ddof=1);
    # justified by sigma_run/sigma_rot = 0.97-1.06 (CPU) on cosmo_172798.  Removes the cross-cosmology transfer of
    # cosmo_172798's sigma used in v2 (cosmo_002971's own sigma is 1.1-2.4x larger).
    res['sigma_v3'] = 'per-cosmology std over its own 4 gravity-only rotations (ddof=1), per realisation'
    for key in B[COSMO[0]][0]:
        for c in COSMO:
            dm = np.array([D[c][r][key] for r in range(4)])
            sig = dm.std(0, ddof=1)
            d = np.array([B[c][r][key] - D[c][r][key] for r in range(4)])
            res.setdefault('cpu_v3', {}).setdefault(c, {})[f'{key[0]}/{key[1]}'] = summarise(d, sig)
            if sf.exists():
                s2 = S[f'{key[0]}/{key[1]}/values|s_run']
                good = (sig > 0) & (s2 > 0)
                res.setdefault('sigma_ratio_own_over_172798', {}).setdefault(c, {})[f'{key[0]}/{key[1]}'] = \
                    [float(np.percentile(sig[good]/s2[good], q)) for q in (5, 50, 95)]
    out = HERE/'reports'/'baryonification'/'baryon_response_noise_units_v3.json'
    out.write_text(json.dumps(res, indent=1) + '\n')
    for c in COSMO:
        dr = draws[c]
        v = res['cpu'][c]
        v3 = res['cpu_v3'][c]
        print('  v3 (own-rotation sigma):', ' | '.join(f"{s}: " + ' '.join(f"{t[:4]} {v3[f'{s}/{t}']['median']:.2f}/{v3[f'{s}/{t}']['p95']:.2f}" for t in STATS) for s in SETS))
        if 'cpu_v2' in res:
            v2 = res['cpu_v2'][c]
            print('  v2 (N-body sigma):', ' | '.join(f"{s}: " + ' '.join(f"{t[:4]} {v2[f'{s}/{t}']['median']:.2f}/{v2[f'{s}/{t}']['p95']:.2f}" for t in STATS) for s in SETS))
        print(c, f"logMc {np.log10(dr['M_c']):.2f} theta {dr['theta_ej']:.1f} eta {dr['eta']:.3f}")
        for s in SETS:
            print('   ', s, ' '.join(f"{t}: med {v[f'{s}/{t}']['median']:.2f} p95 {v[f'{s}/{t}']['p95']:.2f}"
                                   for t in STATS))
    for k, v in res['gpu_fiducial'].items():
        print('GPU', k, {a: round(b, 2) for a, b in v.items()})


if __name__ == '__main__':
    main()
