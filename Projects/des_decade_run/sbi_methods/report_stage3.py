#!/usr/bin/env python3
"""Stage-3 report (exploratory): statistics comparison (cosmology), nuisance posteriors, plots.

Writes ROOT/stats_v1/report/{cos_table.txt/json, nuis_table.txt/json, *.png} and the pair files for shifts.py.
Observed-data posteriors are shown for the investigation of modelling limitations only (no methodological choice
uses them)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import sbim

OUT = sbim.ROOT / 'stats_v1' / 'report'
OUT.mkdir(parents=True, exist_ok=True)
INF = sbim.ROOT / 'infer'
NUIS = sbim.ROOT / 'stats_v1' / 'nuis'
SAMPLES = ['DESY6', 'BFD', 'SGC', 'NGC', 'J4']
STATS = ['mom2', 'mom3', 'mom2+mom3', 'peaks', 'pdf', 'minkowski', 'mom2+peaks', 'mom2+pdf', 'mom2+minkowski',
         'mom3+peaks+pdf+minkowski', 'mom2+mom3+peaks+pdf+minkowski']
SHORT = {'mom3+peaks+pdf+minkowski': 'allNG', 'mom2+mom3+peaks+pdf+minkowski': 'mom2+allNG'}
COL = {'mom2': '#1f4e9c', 'mom3': '#7aa6e0', 'mom2+mom3': '#2b8a3e', 'peaks': '#d9480f', 'pdf': '#a61e4d',
       'minkowski': '#7048e8', 'mom2+peaks': '#f08c00', 'mom2+pdf': '#e64980', 'mom2+minkowski': '#9775fa',
       'mom3+peaks+pdf+minkowski': '#495057', 'mom2+mom3+peaks+pdf+minkowski': '#000000'}


def cos_name(S, st, joint='direct'):
    pca = '' if st in ('mom2', 'mom3', 'mom2+mom3') else '__pca96'
    if S == 'J4':
        if joint == 'sep':
            return f'J4sep__{st}__vmim_cos_k4_pca96__npe_mixed_K3'
        S = 'DESY6+BFD+SGC+NGC'
    return f'{S}__{st}__mixed__vmim__cos_k4{pca}__npe_mixed_K3'


def load_rows(n):
    d = np.load(INF / n.replace('|', '++') / 'rows.npz')
    return d


def paired(a, b):
    """mean (logq_b - logq_a) over all test rows, s.e. from per-simulation means. Positive: b better."""
    A, B = load_rows(a), load_rows(b)
    assert np.array_equal(A['test_sim'], B['test_sim'])
    d = B['test_logq'] - A['test_logq']
    s = A['test_sim']
    per = np.array([d[s == k].mean() for k in np.unique(s)])
    return float(d.mean()), float(per.std(ddof=1) / np.sqrt(len(per)))


def cos_table():
    rows, lines = [], []
    lines.append(f"{'sample':6s} {'joint':6s} {'statistic':22s} {'NLL':>7s} {'dNLL_vs_mom2':>14s} {'sOm':>6s} {'ss8':>6s} "
                 f"{'sS8':>6s} {'c68':>4s} {'c95':>4s} {'c68fl':>5s} | data Om, S8 (exploratory)")
    for S in SAMPLES:
        for joint in (('direct', 'sep') if S == 'J4' else ('direct',)):
            base = cos_name(S, 'mom2', joint)
            for st in STATS:
                n = cos_name(S, st, joint)
                f = INF / n / 'results.json'
                if not f.exists():
                    lines.append(f'{S:6s} {joint:6s} {SHORT.get(st, st):22s} missing')
                    continue
                r = json.load(open(f))
                t = r['test']['all']
                fl = r['test'].get('flagged')
                x = np.load(INF / n / 'data_samples.npy')
                S8 = x[:, 1] * np.sqrt(x[:, 0] / .3)
                try:
                    dd, se = paired(base, n)
                except Exception:
                    dd, se = np.nan, np.nan
                row = dict(sample=S, joint=joint, stat=st, name=n, nll=t['nll'], nll_se=t['nll_se'], dnll=dd, dnll_se=se,
                           sigma=t['sigma'], cov68=t['cov68'], cov95=t['cov95'], cov68_flagged=fl['cov68'] if fl else None,
                           n_flagged=fl['n'] if fl else 0, pull_mean=t['pull_mean'], pull_std=t['pull_std'],
                           data=dict(Om=[float(x[:, 0].mean()), float(x[:, 0].std())],
                                     s8=[float(x[:, 1].mean()), float(x[:, 1].std())],
                                     S8=[float(S8.mean()), float(S8.std())]),
                           fid_sigma=r['fid']['all']['sigma'])
                rows.append(row)
                lines.append(f"{S:6s} {joint:6s} {SHORT.get(st, st):22s} {t['nll']:7.3f} {dd:+7.3f}+-{se:5.3f} "
                             f"{t['sigma'][0]:6.4f} {t['sigma'][1]:6.4f} {t['sigma'][2]:6.4f} {t['cov68']:4.2f} "
                             f"{t['cov95']:4.2f} {(fl['cov68'] if fl else np.nan):5.2f} | "
                             f"{x[:, 0].mean():.3f}+-{x[:, 0].std():.3f}, {S8.mean():.3f}+-{S8.std():.3f}")
    (OUT / 'cos_table.txt').write_text('\n'.join(lines) + '\n')
    sbim.save_json(rows, OUT / 'cos_table.json')
    print('\n'.join(lines))
    return rows


def cos_plots():
    for S in SAMPLES:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
        for k, sts in enumerate((['mom2', 'mom3', 'peaks', 'pdf', 'minkowski', 'mom3+peaks+pdf+minkowski'],
                                 ['mom2', 'mom2+mom3', 'mom2+peaks', 'mom2+pdf', 'mom2+minkowski',
                                  'mom2+mom3+peaks+pdf+minkowski'])):
            for st in sts:
                f = INF / cos_name(S, st) / 'data_samples.npy'
                if not f.exists():
                    continue
                x = np.load(f)
                S8 = x[:, 1] * np.sqrt(x[:, 0] / .3)
                H, xe, ye = np.histogram2d(x[:, 0], S8, bins=40, range=[[.15, .5], [.6, 1.0]])
                H = H.T / H.sum()
                hs = np.sort(H.ravel())[::-1]
                lev = [hs[np.searchsorted(np.cumsum(hs), q)] for q in (.95, .68)]
                ax[k].contour(.5 * (xe[1:] + xe[:-1]), .5 * (ye[1:] + ye[:-1]), H, levels=sorted(set(lev)),
                              colors=COL[st], linewidths=[1, 1.8][:len(set(lev))])
                ax[k].plot([], [], color=COL[st], label=SHORT.get(st, st))
            ax[k].set_xlabel(r'$\Omega_m$')
            ax[k].set_ylabel(r'$S_8$')
            ax[k].legend(fontsize=7, frameon=False)
            ax[k].set_title(f"{S}: {'single statistics' if k == 0 else 'mom2 + statistic'} (exploratory, data)", fontsize=9)
        plt.tight_layout()
        plt.savefig(OUT / f'cos_data_{S}.png', dpi=120)
        plt.close()


def prior_samples(name, ia):
    P, ia_nla, _, _ = sbim.params()
    sp = sbim.splits()
    rows = sbim.ia_mask(ia_nla, ia)
    m = np.zeros(rows.shape, bool)
    m[sp['npe_train']] = True
    return P, m & rows


def nuis_table():
    rows, lines = [], []
    for f in sorted(NUIS.glob('*/results.json')):
        r = json.load(open(f))
        for g, v in r['groups'].items():
            for j, n in enumerate(v['names']):
                if n in sbim.COSMO and g != 'cos':
                    continue
                d = v['data']
                rows.append(dict(run=r['name'], ia=r['ia'], group=g, param=n, test_std_ratio=v['std_ratio'][j],
                                 marg68=v['marg68'][j], marg95=v['marg95'][j], group_cov68=v['cov68'],
                                 group_cov95=v['cov95'], bias_over_std=v['bias_over_std'][j],
                                 data_mean=d['mean'][j], data_std=d['std'][j], data_std_ratio=d['std_ratio'][j],
                                 edge_lo=d['edge_lo'][j], edge_hi=d['edge_hi'][j], edge_lo_pct=d['edge_lo_pct'][j],
                                 edge_hi_pct=d['edge_hi_pct'][j], lo=v['lo'][j], hi=v['hi'][j]))
    for x in rows:
        flag = ''
        if x['edge_lo_pct'] > .95 or x['edge_hi_pct'] > .95:
            flag = 'EDGE' + ('-lo' if x['edge_lo_pct'] > .95 else '-hi')
        lines.append(f"{x['run']:42s} {x['group']:12s} {x['param']:22s} test std/prior {x['test_std_ratio']:.2f} "
                     f"m68 {x['marg68']:.2f} | data {x['data_mean']:+.3f}+-{x['data_std']:.3f} (std/prior "
                     f"{x['data_std_ratio']:.2f}) edge lo/hi {x['edge_lo']:.2f}/{x['edge_hi']:.2f} "
                     f"pct {x['edge_lo_pct']:.2f}/{x['edge_hi_pct']:.2f} {flag}")
    (OUT / 'nuis_table.txt').write_text('\n'.join(lines) + '\n')
    sbim.save_json(rows, OUT / 'nuis_table.json')
    return rows


def nuis_plots():
    """Prior vs posterior (data) per nuisance parameter, statistics overlaid; one figure per (sample, IA model)."""
    P, ia_nla, _, _ = sbim.params()
    sp = sbim.splits()
    for S in ['DESY6', 'BFD', 'SGC', 'NGC', 'J4sep']:
        for ia in ('nla', 'halo', 'mixed'):
            runs = {st: NUIS / f'{S}__{st}__{ia}' for st in ['mom2', 'mom2+mom3', 'mom3+peaks+pdf+minkowski',
                                                             'mom2+mom3+peaks+pdf+minkowski']}
            runs = {k: v for k, v in runs.items() if (v / 'results.json').exists()}
            if not runs:
                continue
            r0 = json.load(open(next(iter(runs.values())) / 'results.json'))
            params = []
            for g, v in r0['groups'].items():
                for n in v['names']:
                    if n not in params and (n not in sbim.COSMO or g == 'cos'):
                        params.append((g, n))
            nc = 6
            nr = int(np.ceil(len(params) / nc))
            fig, axs = plt.subplots(nr, nc, figsize=(2.4 * nc, 2.0 * nr))
            axs = np.atleast_2d(axs)
            rows = sbim.ia_mask(ia_nla, ia)
            m = np.zeros(rows.shape, bool)
            m[sp['npe_train']] = True
            m &= rows
            for k, (g, n) in enumerate(params):
                ax = axs.flat[k]
                pr = P[n][m]
                lo, hi = np.nanmin(P[n][rows]), np.nanmax(P[n][rows])
                bins = np.linspace(lo, hi, 31)
                ax.hist(pr, bins=bins, density=True, color='#ced4da', label='prior')
                for st, d in runs.items():
                    f = d / f'data_samples_{g.replace(":", "_")}.npz'
                    if not f.exists():
                        continue
                    z = np.load(f)
                    j = list(z['names']).index(n)
                    ax.hist(z['samples'][:, j], bins=bins, density=True, histtype='step', color=COL[st], lw=1.3,
                            label=SHORT.get(st, st))
                ax.set_title(n, fontsize=7)
                ax.tick_params(labelsize=6)
                ax.set_yticks([])
            for ax in axs.flat[len(params):]:
                ax.axis('off')
            axs.flat[0].legend(fontsize=5, frameon=False)
            fig.suptitle(f'{S}, {ia} IA: prior (grey) vs observed-data posterior (exploratory)', fontsize=9)
            plt.tight_layout()
            plt.savefig(OUT / f'nuis_prior_post_{S}_{ia}.png', dpi=110)
            plt.close()


def corner(S, ia, stats=('mom2', 'mom2+mom3+peaks+pdf+minkowski')):
    """Joint posterior of (Omega_m, sigma_8, b_0..3, IA amplitude, IA eta) from the scia group."""
    g = f'scia_{S}'
    files = {st: NUIS / f'{S}__{st}__{ia}' / f'data_samples_{g}.npz' for st in stats}
    files = {k: v for k, v in files.items() if v.exists()}
    if not files:
        return
    z0 = np.load(next(iter(files.values())))
    names = list(z0['names'])
    n = len(names)
    fig, axs = plt.subplots(n, n, figsize=(1.45 * n, 1.45 * n))
    for st, f in files.items():
        x = np.load(f)['samples']
        for i in range(n):
            for j in range(n):
                ax = axs[i, j]
                if j > i:
                    ax.axis('off')
                    continue
                if i == j:
                    ax.hist(x[:, i], bins=30, histtype='step', density=True, color=COL[st])
                else:
                    H, xe, ye = np.histogram2d(x[:, j], x[:, i], bins=25)
                    H = H.T / H.sum()
                    hs = np.sort(H.ravel())[::-1]
                    lev = sorted(set(hs[np.searchsorted(np.cumsum(hs), q)] for q in (.95, .68)))
                    ax.contour(.5 * (xe[1:] + xe[:-1]), .5 * (ye[1:] + ye[:-1]), H, levels=lev, colors=COL[st],
                               linewidths=.8)
                ax.tick_params(labelsize=4)
                if i == n - 1:
                    ax.set_xlabel(names[j].split(':')[-1], fontsize=6)
                if j == 0 and i > 0:
                    ax.set_ylabel(names[i].split(':')[-1], fontsize=6)
    for st in files:
        axs[0, n - 1].plot([], [], color=COL[st], label=SHORT.get(st, st))
    axs[0, n - 1].legend(fontsize=6, frameon=False)
    fig.suptitle(f'{S} {ia} IA: cosmology-SC-IA joint posterior (observed data, exploratory)', fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / f'corner_scia_{S}_{ia}.png', dpi=110)
    plt.close()


def pairs_files():
    L = []
    for S in SAMPLES:
        for st in STATS[1:]:
            L.append(f'stat {S}: mom2 vs {SHORT.get(st, st)} | cos | {cos_name(S, "mom2")} | {cos_name(S, st)}')
        L.append(f'stat {S}: allNG vs mom2+allNG | cos | {cos_name(S, STATS[-2])} | {cos_name(S, STATS[-1])}')
    for st in ['mom2', 'mom2+mom3', 'mom3+peaks+pdf+minkowski', 'mom2+mom3+peaks+pdf+minkowski', 'peaks', 'pdf',
               'minkowski', 'mom3']:
        for a, b in (('DESY6', 'BFD'), ('DESY6', 'SGC'), ('DESY6', 'NGC'), ('SGC', 'NGC'), ('BFD', 'SGC'), ('BFD', 'NGC')):
            L.append(f'sample {SHORT.get(st, st)}: {a} vs {b} | cos | {cos_name(a, st)} | {cos_name(b, st)}')
    (OUT / 'pairs_cos.txt').write_text('\n'.join(L) + '\n')
    N = []
    for S in ['DESY6', 'BFD', 'SGC', 'NGC']:
        for ia in ('nla', 'halo'):
            for g in ['ia', 'bar', f'sc:{S}', f'slope:{S}', f'cal:{S}']:
                for a, b in (('mom2', 'mom3+peaks+pdf+minkowski'), ('mom2', 'mom2+mom3+peaks+pdf+minkowski')):
                    N.append(f'nuis {S} {ia} {g}: {a} vs {SHORT.get(b, b)} | nuis:{g} | {S}__{a}__{ia} | {S}__{b}__{ia}')
    (OUT / 'pairs_nuis.txt').write_text('\n'.join(N) + '\n')


def diag_table():
    lines = [f"{'sample':6s} {'statistic':14s} {'variant':8s} {'NLL':>7s} {'dNLL vs base':>14s} | data Om, S8"]
    rows = []
    for S in ['DESY6', 'BFD', 'SGC', 'NGC']:
        for st in ['mom2', 'mom3', 'peaks', 'pdf', 'minkowski', 'mom2+mom3+peaks+pdf+minkowski']:
            base = cos_name(S, st)
            for v, suf in (('base', None), ('nob0', '__DIAG_nob0'), ('no3', '__DIAG_no3'),
                           ('noflag', '__DIAG_noflag')):
                n = base if suf is None else f'{S}__{st}__mixed__vmim__cos_k4__pca96{suf}__npe_mixed_K3' + \
                    ('__DIAG_noflag' if v == 'noflag' else '')
                f = INF / n / 'results.json'
                if not f.exists():
                    continue
                r = json.load(open(f))
                x = np.load(INF / n / 'data_samples.npy')
                S8 = x[:, 1] * np.sqrt(x[:, 0] / .3)
                dd, se = paired(base, n) if v != 'base' else (0., 0.)
                t = r['test']['all']
                rows.append(dict(sample=S, stat=st, variant=v, name=n, nll=t['nll'], dnll=dd, dnll_se=se,
                                 sigma=t['sigma'], data_Om=[float(x[:, 0].mean()), float(x[:, 0].std())],
                                 data_S8=[float(S8.mean()), float(S8.std())]))
                lines.append(f"{S:6s} {SHORT.get(st, st):14s} {v:8s} {t['nll']:7.3f} {dd:+7.3f}+-{se:5.3f} | "
                             f"{x[:, 0].mean():.3f}+-{x[:, 0].std():.3f}, {S8.mean():.3f}+-{S8.std():.3f}")
    (OUT / 'diag_table.txt').write_text('\n'.join(lines) + '\n')
    sbim.save_json(rows, OUT / 'diag_table.json')
    L = []
    for r in rows:
        if r['variant'] != 'base':
            L.append(f"diag {r['sample']} {SHORT.get(r['stat'], r['stat'])} {r['variant']} | cos | "
                     f"{cos_name(r['sample'], r['stat'])} | {r['name']}")
    (OUT / 'pairs_diag.txt').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    import sys
    what = sys.argv[1:] or ['cos', 'nuis', 'diag', 'pairs']
    if 'cos' in what:
        cos_table()
        cos_plots()
    if 'pairs' in what:
        pairs_files()
    if 'nuis' in what:
        nuis_table()
        nuis_plots()
        for S in ['DESY6', 'BFD', 'SGC', 'NGC']:
            for ia in ('nla', 'halo'):
                corner(S, ia)
    if 'diag' in what:
        diag_table()
