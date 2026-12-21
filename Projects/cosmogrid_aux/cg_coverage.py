#!/usr/bin/env python3
"""Coverage of the CosmoGridV1 grid (2,500 cosmologies) in the Gower St DES/DECADE parameter domain.

Reference domains (reports/coverage/gower_params.npz from cg_gower_params.py):
  LCDM : the 801 simulations of the measured LCDM production (runsW + runsX), 5-D (Om, s8, h, ns, Ob); CosmoGrid w0 is
         ignored for the 5-D test and reported separately (|w0 + 1| bands).
  wCDM : LCDM production + Gower wCDM design (GowerSt2 runsU/V proxies), 6-D (Om, s8, h, ns, Ob, w0).
Parameters are normalised by the min-max range of the reference set.  For every CosmoGrid point:
  in_hull  : inside the convex hull of the reference points (LP feasibility),
  d5       : distance to the 5th nearest reference point; q95 = 95th percentile of the leave-one-out d5 of the
             reference points themselves.
Classes: overlapping = in_hull and d5 <= q95; boundary = in_hull xor (d5 <= q95); out-of-domain = outside the hull
and d5 > q95.  Also the fraction inside the per-parameter (box) ranges.
Conventions checked: CosmoGrid Om includes neutrinos (Om = O_cdm + Ob + O_nu), s8 = total-matter sigma8
(CAMB total matches s8 to < 0.03%; sigma8_cb is 0.3-0.7% higher); m_nu = 3 x 0.02 eV fixed (sum 0.06), wa = 0.
Gower: Omega_m includes nu, sigma8 total matter (CAMB from A_s), sum m_nu 0.06-0.14 eV.

Outputs: reports/coverage/{coverage.json, cosmogrid_classes.csv, corner_*.png}
"""
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
OUT = HERE/'reports'/'coverage'
DATA = Path('/pscratch/sd/m/mgatti/cosmogrid_aux/reports_data/coverage')   # binary products off the home quota
META = '/global/cfs/cdirs/des/cosmogrid/CosmoGridV1_metainfo.h5'
NAMES = ['Omega_m', 'sigma_8', 'h', 'n_s', 'Omega_b', 'w0']
LABELS = [r'$\Omega_m$', r'$\sigma_8$', r'$h$', r'$n_s$', r'$\Omega_b$', r'$w_0$', r'$S_8$']


def in_hull(points, x):
    n = len(points)
    A = np.vstack([points.T, np.ones(n)])
    out = np.zeros(len(x), bool)
    for i, xi in enumerate(x):
        res = linprog(np.zeros(n), A_eq=A, b_eq=np.append(xi, 1.0), bounds=(0, None), method='highs')
        out[i] = res.status == 0
    return out


def classify(ref, cg, k=5):
    lo, hi = ref.min(0), ref.max(0)
    rn, cn = (ref - lo)/(hi - lo), (cg - lo)/(hi - lo)
    tree = cKDTree(rn)
    dref = tree.query(rn, k + 1)[0][:, -1]          # leave-one-out (first neighbour is the point itself)
    q95 = float(np.quantile(dref, 0.95))
    d5 = tree.query(cn, k)[0][:, -1]
    hull = in_hull(rn, cn)
    box = np.all((cn >= 0) & (cn <= 1), axis=1)
    cls = np.where(hull & (d5 <= q95), 'overlapping', np.where(~hull & (d5 > q95), 'out-of-domain', 'boundary'))
    return dict(cls=cls, d5=d5, q95=q95, hull=hull, box=box, dref=dref)


def corner(ref_sets, cg, cls, fname, dims):
    nd = len(dims)
    fig, axes = plt.subplots(nd, nd, figsize=(2.2*nd, 2.2*nd))
    colors = {'overlapping': '#1b9e77', 'boundary': '#d95f02', 'out-of-domain': '#7570b3'}
    for i in range(nd):
        for j in range(nd):
            ax = axes[i, j]
            if j > i:
                ax.axis('off')
                continue
            if i == j:
                for name, (r, c) in ref_sets.items():
                    ax.hist(r[:, dims[i]], bins=30, histtype='step', color=c, density=True, label=name)
                ax.hist(cg[:, dims[i]], bins=30, histtype='step', color='k', density=True, label='CosmoGridV1 grid')
            else:
                for name, (r, c) in ref_sets.items():
                    ax.scatter(r[:, dims[j]], r[:, dims[i]], s=2, color=c, alpha=0.5, rasterized=True)
                for k, col in colors.items():
                    m = cls == k
                    ax.scatter(cg[m, dims[j]], cg[m, dims[i]], s=2, color=col, alpha=0.6, marker='x', rasterized=True,
                               label=f'CG {k} ({m.sum()})')
            if i == nd - 1:
                ax.set_xlabel(LABELS[dims[j]])
            if j == 0 and i > 0:
                ax.set_ylabel(LABELS[dims[i]])
    h1, l1 = axes[nd - 1, 0].get_legend_handles_labels()
    h2, l2 = axes[0, 0].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc='upper right', markerscale=4, fontsize=9)
    fig.tight_layout()
    fig.savefig(fname, dpi=110)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = np.load(DATA/'gower_params.npz')
    keys = list(g['keys'])
    idx = [keys.index(n) for n in NAMES]
    lcdm = g['lcdm_production'][:, idx]
    wproxy = g['wcdm_design_proxy'][:, idx]
    w0wa = g['w0wa_design'][:, idx]
    with h5py.File(META, 'r') as h:
        p = h['parameters/grid'][:]
        fid = h['parameters/fiducial'][:]
    cg = np.stack([p['Om'], p['s8'], p['H0']/100, p['ns'], p['Ob'], p['w0']], 1)
    s8 = lambda a: a[:, 1]*np.sqrt(a[:, 0]/0.3)
    res = {}
    # LCDM production, 5-D (w0 ignored) and w0 bands
    c5 = classify(lcdm[:, :5], cg[:, :5])
    w0d = np.abs(cg[:, 5] + 1)
    res['lcdm_5d'] = dict(n_ref=len(lcdm), q95=c5['q95'],
                          counts={k: int((c5['cls'] == k).sum()) for k in ('overlapping', 'boundary', 'out-of-domain')},
                          in_box=int(c5['box'].sum()), in_hull=int(c5['hull'].sum()),
                          overlapping_and_w0_within={str(t): int(((c5['cls'] == 'overlapping') & (w0d < t)).sum())
                                                     for t in (0.05, 0.1, 0.2, 0.3)})
    # wCDM domain: LCDM production + wCDM design proxy, 6-D
    ref6 = np.vstack([lcdm, wproxy])
    c6 = classify(ref6, cg)
    res['wcdm_6d'] = dict(n_ref=len(ref6), q95=c6['q95'],
                          counts={k: int((c6['cls'] == k).sum()) for k in ('overlapping', 'boundary', 'out-of-domain')},
                          in_box=int(c6['box'].sum()), in_hull=int(c6['hull'].sum()))
    # per-parameter ranges
    res['ranges'] = {n: dict(cosmogrid=[float(cg[:, i].min()), float(cg[:, i].max())],
                             gower_lcdm=[float(lcdm[:, i].min()), float(lcdm[:, i].max())],
                             gower_wcdm_proxy=[float(wproxy[:, i].min()), float(wproxy[:, i].max())],
                             gower_w0wa=[float(w0wa[:, i].min()), float(w0wa[:, i].max())])
                     for i, n in enumerate(NAMES)}
    res['ranges']['S8'] = dict(cosmogrid=[float(s8(cg).min()), float(s8(cg).max())],
                               gower_lcdm=[float(s8(lcdm).min()), float(s8(lcdm).max())],
                               gower_wcdm_proxy=[float(s8(wproxy).min()), float(s8(wproxy).max())])
    res['fixed_differences'] = dict(
        m_nu_sum_eV=dict(cosmogrid=0.06, gower=[float(g['lcdm_production'][:, 7].min()),
                                                float(g['lcdm_production'][:, 7].max())]),
        wa=dict(cosmogrid=0.0, gower_w0wa=[float(w0wa[:, 6].min()) if w0wa.shape[1] > 6 else None,
                                           float(g['w0wa_design'][:, 6].max())]),
        notes='CosmoGrid Om includes nu; s8 total matter; neutrinos 3 degenerate x 0.02 eV. Gower: 1 massive '
              'species (package treats as 3 degenerate), sum 0.06-0.14 eV.')
    # fiducial and derivative cosmologies
    fidc = np.stack([fid['Om'], fid['s8'], fid['H0']/100, fid['ns'], fid['Ob'], fid['w0']], 1)
    cf = classify(lcdm[:, :5], fidc[:, :5])
    res['fiducial_set_lcdm_5d'] = {fid['delta'][i].decode(): cf['cls'][i] for i in range(len(fid))}
    (OUT/'coverage.json').write_text(json.dumps(res, indent=1, default=str) + '\n')
    with open(OUT/'cosmogrid_classes.csv', 'w') as fh:
        fh.write('cosmo,Om,s8,h,ns,Ob,w0,S8,class_lcdm5d,d5_lcdm5d,class_wcdm6d,d5_wcdm6d\n')
        for i in range(len(cg)):
            fh.write(f"{p['path_par'][i].decode().rstrip('/').split('/')[-1]}," + ','.join(f'{v:.6g}' for v in cg[i])
                     + f",{s8(cg)[i]:.5f},{c5['cls'][i]},{c5['d5'][i]:.4f},{c6['cls'][i]},{c6['d5'][i]:.4f}\n")
    # plots: (Om, s8, S8, w0, h, ns, Ob)
    aug = lambda a: np.column_stack([a, s8(a)])
    dims = [0, 1, 6, 5, 2, 3, 4]
    corner({'Gower LCDM production (801)': (aug(lcdm), '#999999')}, aug(cg), c5['cls'],
           OUT/'corner_vs_gower_lcdm_production.png', dims)
    corner({'Gower LCDM production': (aug(lcdm), '#999999'), 'Gower wCDM design proxy': (aug(wproxy), '#e7298a')},
           aug(cg), c6['cls'], OUT/'corner_vs_gower_wcdm.png', dims)
    print(json.dumps({k: v for k, v in res.items() if k != 'ranges'}, indent=1, default=str))
    print(json.dumps(res['ranges'], indent=None))


if __name__ == '__main__':
    main()
