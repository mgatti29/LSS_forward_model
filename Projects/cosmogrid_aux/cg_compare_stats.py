#!/usr/bin/env python3
"""Production CPU statistics of the CosmoGrid pilot mocks vs the Gower St LCDM production archive.

Data vector per (sample, statistic): the 'values' arrays of stats_<model>_b<b>_r<r>.npz (frozen config v1).
1. Baryon response of CosmoGrid: (baryonified - gravity-only)/sigma, same mocks/noise (paired), per statistic.
2. Local-linear Gower prediction: for a CosmoGrid cosmology take the K nearest Gower LCDM production sims in
   (Omega_m, sigma_8, h, n_s, Omega_b) normalised by the Gower ranges, all 4 rotations, model 'nla' b0 (Gower has
   NLA IA and its own baryon draw; both act as extra scatter here); weighted linear regression of every entry on the 5
   parameters, prediction at the CosmoGrid cosmology; z = (CG - pred)/sigma_res with sigma_res the residual scatter of
   the Gower sims.  Reported per statistic: mean z (signed), median |z|, fraction |z| > 3, averaged over 4 rotations.
Outputs reports/compatibility/stats_vs_gower.json and stats_vs_gower.png.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
CG = Path('/pscratch/sd/m/mgatti/cosmogrid_aux/v0_pilot/stats_cpu')
MOCKS = Path('/pscratch/sd/m/mgatti/cosmogrid_aux/v0_pilot/mocks')
GW = Path('/global/cfs/cdirs/m5099/des_decade_run_outputs/measurements/lcdm/cpu/extracted')
OUT = HERE/'reports'/'compatibility'
SETS = ['DESY6', 'NGC', 'SGC', 'BFD']
STATS = ['moments', 'peaks', 'minkowski', 'pdf', 'cumulants']
PK = ['Omega_m', 'sigma_8', 'h', 'n_s', 'Omega_b']
K = 60


def vec(path):
    z = np.load(path, allow_pickle=True)
    return {(s, t): np.asarray(z[f'{s}/{t}/values'], float) for s in SETS for t in STATS if f'{s}/{t}/values' in z}


def gower_table():
    cache = Path('/pscratch/sd/m/mgatti/cosmogrid_aux/reports_data/gower_cpu_stats_nla_b0.npz')
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return d['params'], d['vecs'].item()
    params, vecs = [], {}
    for sim in sorted(GW.glob('runs*/run*')):
        for r in range(4):
            f = sim/f'stats_nla_b0_r{r}.npz'
            if not f.exists():
                continue
            z = np.load(f, allow_pickle=True)
            params.append([float(z[f'params/DESY6/{k}']) for k in PK])
            for key in [(s, t) for s in SETS for t in STATS]:
                vecs.setdefault(key, []).append(np.asarray(z[f'{key[0]}/{key[1]}/values'], float))
    params = np.array(params)
    vecs = {k: np.array(v) for k, v in vecs.items()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, params=params, vecs=np.array(vecs, dtype=object))
    return params, vecs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    P, V = gower_table()
    lo, hi = P.min(0), P.max(0)
    res = {'n_gower_entries': int(len(P)), 'K': K}
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    for sim in sorted(d for d in CG.glob('*/*') if not d.name.endswith('_dmo')):
        rel = f'{sim.parent.name}/{sim.name}'
        meta = json.loads((next(MOCKS.glob(f'*/{rel}'))/'cosmogrid_meta.json').read_text())
        sp = meta['sims_parameters']
        x = np.array([sp[k] for k in PK])
        files = sorted(sim.glob('stats_noia_b0_r*.npz'))
        if not files:
            continue
        cg = [vec(f) for f in files]
        out = {'params': dict(zip(PK, x.tolist())), 'n_rot': len(files)}
        # baryon response (paired)
        dmo = sim.parent/(sim.name + '_dmo')
        if dmo.exists():
            dm = [vec(f) for f in sorted(dmo.glob('stats_noia_b0_r*.npz'))]
            br = {}
            for key in cg[0]:
                d = np.array([c[key] - m[key] for c, m in zip(cg, dm)])
                sig = V[key].std(0) + 1e-30
                br[f'{key[0]}/{key[1]}'] = dict(mean_abs_over_sigma=float(np.mean(np.abs(d.mean(0))/sig)),
                                                max_abs_over_sigma=float(np.max(np.abs(d.mean(0))/sig)))
            out['baryon_response'] = br
        # local linear Gower prediction
        u = (P - lo)/(hi - lo)
        ux = (x - lo)/(hi - lo)
        dist = np.sqrt(((u - ux)**2).sum(1))
        idx = np.argsort(dist)[:K*4]
        out['gower_neighbour_radius'] = float(dist[idx].max())
        out['outside_gower_box'] = bool(np.any(ux < 0) | np.any(ux > 1))
        A = np.c_[np.ones(len(idx)), P[idx] - x]
        w = np.exp(-0.5*(dist[idx]/dist[idx].max())**2)
        comp = {}
        allz = []
        for key in cg[0]:
            Y = V[key][idx]
            coef, *_ = np.linalg.lstsq(A*w[:, None], Y*w[:, None], rcond=None)
            pred = coef[0]
            resid = Y - A @ coef
            sig = resid.std(0)*np.sqrt(len(idx)/(len(idx) - A.shape[1])) + 1e-30
            zz = np.array([(c[key] - pred)/sig for c in cg])
            good = V[key].std(0) > 0
            zz = zz[:, good]
            allz.append(zz.mean(0))
            comp[f'{key[0]}/{key[1]}'] = dict(mean_z=float(zz.mean()), median_abs_z=float(np.median(np.abs(zz))),
                                              frac_abs_z_gt3=float(np.mean(np.abs(zz) > 3)),
                                              rot_mean_median_abs_z=float(np.median(np.abs(zz.mean(0)))),
                                              n=int(zz.shape[1]))
        out['vs_gower_local_linear'] = comp
        res[rel] = out
        labels = list(comp)
        ax[0].plot(range(len(labels)), [comp[k]['mean_z'] for k in labels], 'o-', label=rel)
        if 'baryon_response' in out:
            ax[1].plot(range(len(labels)), [out['baryon_response'][k]['mean_abs_over_sigma'] for k in labels], 'o-',
                       label=rel)
    for a, t in zip(ax, ('mean z: CosmoGrid vs local-linear Gower (per-realisation sigma)',
                         'mean |baryonified - DMO| / sigma (paired)')):
        a.set_xticks(range(len(labels)))
        a.set_xticklabels(labels, rotation=90, fontsize=7)
        a.set_title(t, fontsize=9)
        a.axhline(0, color='k', lw=0.5)
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT/'stats_vs_gower.png', dpi=110)
    (OUT/'stats_vs_gower.json').write_text(json.dumps(res, indent=1) + '\n')
    for k, v in res.items():
        if isinstance(v, dict) and 'vs_gower_local_linear' in v:
            print(k, v['params'], 'radius', round(v['gower_neighbour_radius'], 3), 'outside', v['outside_gower_box'])
            for s, c in v['vs_gower_local_linear'].items():
                b = v.get('baryon_response', {}).get(s, {})
                print(f'  {s:18s} mean_z {c["mean_z"]:+.2f} med|z| {c["median_abs_z"]:.2f} rotmean med|z| '
                      f'{c["rot_mean_median_abs_z"]:.2f} f>3 {c["frac_abs_z_gt3"]:.3f}  bary {b.get("mean_abs_over_sigma", 0):.2f}')


if __name__ == '__main__':
    main()
