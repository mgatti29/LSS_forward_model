#!/usr/bin/env python3
"""Observed-data posteriors from Minkowski functionals, cosmology + all nuisances (exploratory, 2026-12-13).

Inputs: stage-3f nuisance runs ROOT/stats_v1/nuis/<S>__{minkowski,mom2+minkowski}__<ia>/ (stage3_nuis_mink.sh) and the
stage-3b mom2 runs as reference.  Per dataset (DESY6, BFD, SGC, NGC, J4sep) and IA training set (nla, halo, mixed):
  mink_post_<S>_<ia>.png    prior (grey) vs data posterior of every parameter, each panel annotated with the
                            held-out posterior/prior std of the Minkowski run (how informative it is on simulations)
                            and the data's prior-edge percentile when it is beyond 0.95;
  mink_corner_<S>_<ia>.png  joint posterior of (Omega_m, sigma_8, b_0..3, two leading IA parameters), nla/halo only;
  mink_cos_<S>.png          (Omega_m, S8) from the cos group, three IA training sets;
  mink_table.txt            data mean +- std, held-out std/prior, marginal 68% coverage, edge percentiles.
Nothing here feeds a methodological choice; posteriors are shown to study modelling limitations only."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import sbim

NUIS = sbim.ROOT / 'stats_v1' / 'nuis'
OUT = sbim.ROOT / 'stats_v1' / 'report' / 'minkowski'
OUT.mkdir(parents=True, exist_ok=True)
DATASETS = ['DESY6', 'BFD', 'SGC', 'NGC', 'J4sep']
STATS = ['mom2', 'minkowski', 'mom2+minkowski']
COL = {'mom2': '#1f4e9c', 'minkowski': '#d9480f', 'mom2+minkowski': '#2b8a3e'}
LW = {'mom2': 1.0, 'minkowski': 1.6, 'mom2+minkowski': 1.6}


def load(S, st, ia):
    d = NUIS / f'{S}__{st}__{ia}'
    return (d, json.load(open(d / 'results.json'))) if (d / 'results.json').exists() else (None, None)


def short(n):
    return n.split(':')[-1] + (f" ({n.split(':')[0]})" if ':' in n else '')


def hpd_levels(H):
    hs = np.sort(H.ravel())[::-1]
    return sorted(set(hs[min(np.searchsorted(np.cumsum(hs), q), len(hs) - 1)] for q in (.95, .68)))


def post_plot(S, ia, P, m_tr, rows, lines):
    runs = {st: load(S, st, ia) for st in STATS}
    runs = {k: v for k, v in runs.items() if v[0] is not None}
    if 'minkowski' not in runs:
        return
    r0 = runs['minkowski'][1]
    params = []
    for g, v in r0['groups'].items():
        for j, n in enumerate(v['names']):
            if n not in [p[1] for p in params] and (n not in sbim.COSMO or g == 'cos'):
                params.append((g, n))
    nc = 6
    nr = int(np.ceil(len(params) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(2.5 * nc, 2.15 * nr))
    axs = np.atleast_2d(axs)
    for k, (g, n) in enumerate(params):
        ax = axs.flat[k]
        lo, hi = np.nanmin(P[n][rows]), np.nanmax(P[n][rows])
        bins = np.linspace(lo, hi, 31)
        ax.hist(P[n][m_tr], bins=bins, density=True, color='#dee2e6')
        note = []
        for st, (d, r) in runs.items():
            f = d / f'data_samples_{g.replace(":", "_")}.npz'
            if not f.exists():
                continue
            z = np.load(f)
            j = list(z['names']).index(n)
            ax.hist(z['samples'][:, j], bins=bins, density=True, histtype='step', color=COL[st], lw=LW[st])
            v = r['groups'][g]
            jj = v['names'].index(n)
            dd = v['data']
            if st == 'minkowski':
                note.append(f"sim std/prior {v['std_ratio'][jj]:.2f}")
                if dd['edge_lo_pct'][jj] > .95 or dd['edge_hi_pct'][jj] > .95:
                    note.append('edge ' + ('lo' if dd['edge_lo_pct'][jj] > .95 else 'hi'))
            lines.append(f"{S:6s} {ia:5s} {st:15s} {g:10s} {n:22s} data {dd['mean'][jj]:+.3f} +- {dd['std'][jj]:.3f}"
                         f" | sim std/prior {v['std_ratio'][jj]:.2f} m68 {v['marg68'][jj]:.2f}"
                         f" | edge pct lo/hi {dd['edge_lo_pct'][jj]:.2f}/{dd['edge_hi_pct'][jj]:.2f}")
        ax.set_title(short(n), fontsize=7)
        ax.text(.03, .97, '\n'.join(note), transform=ax.transAxes, fontsize=5.5, va='top', color='#495057')
        ax.tick_params(labelsize=6)
        ax.set_yticks([])
    for ax in axs.flat[len(params):]:
        ax.axis('off')
    hand = [plt.Rectangle((0, 0), 1, 1, color='#dee2e6')] + [plt.Line2D([], [], color=COL[s], lw=LW[s]) for s in runs]
    fig.legend(hand, ['prior'] + list(runs), loc='lower right', fontsize=8, frameon=False, ncol=4)
    fig.suptitle(f'{S}, {ia} IA training: prior vs observed-data posterior, Minkowski functionals '
                 '(exploratory; mock SC noise issues open)', fontsize=9)
    plt.tight_layout(rect=(0, .03, 1, 1))
    plt.savefig(OUT / f'mink_post_{S}_{ia}.png', dpi=120)
    plt.close()


def corner(S, ia):
    files = {st: NUIS / f'{S}__{st}__{ia}' / f'data_samples_scia_{S}.npz' for st in STATS}
    files = {k: v for k, v in files.items() if v.exists()}
    if 'minkowski' not in files:
        return
    names = list(np.load(files['minkowski'])['names'])
    lo = np.load(files['minkowski'])['lo']
    hi = np.load(files['minkowski'])['hi']
    n = len(names)
    fig, axs = plt.subplots(n, n, figsize=(1.5 * n, 1.5 * n))
    for st, f in files.items():
        x = np.load(f)['samples']
        for i in range(n):
            for j in range(n):
                ax = axs[i, j]
                if j > i:
                    ax.axis('off')
                    continue
                if i == j:
                    ax.hist(x[:, i], bins=np.linspace(lo[i], hi[i], 30), histtype='step', density=True,
                            color=COL[st], lw=LW[st])
                    ax.set_xlim(lo[i], hi[i])
                    ax.set_yticks([])
                else:
                    H, xe, ye = np.histogram2d(x[:, j], x[:, i], bins=25, range=[[lo[j], hi[j]], [lo[i], hi[i]]])
                    H = H.T / H.sum()
                    ax.contour(.5 * (xe[1:] + xe[:-1]), .5 * (ye[1:] + ye[:-1]), H, levels=hpd_levels(H),
                               colors=COL[st], linewidths=.8 * LW[st])
                    ax.set_xlim(lo[j], hi[j])
                    ax.set_ylim(lo[i], hi[i])
                ax.tick_params(labelsize=4)
                if i < n - 1:
                    ax.set_xticklabels([])
                else:
                    ax.set_xlabel(names[j].split(':')[-1], fontsize=6)
                if j > 0:
                    ax.set_yticklabels([])
                elif i > 0:
                    ax.set_ylabel(names[i].split(':')[-1], fontsize=6)
    for st in files:
        axs[0, n - 1].plot([], [], color=COL[st], lw=LW[st], label=st)
    axs[0, n - 1].legend(fontsize=7, frameon=False)
    fig.suptitle(f'{S}, {ia} IA: cosmology-SC-IA joint posterior, observed data (68/95%; joint coverage on sims '
                 'is below nominal, indicative only)', fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / f'mink_corner_{S}_{ia}.png', dpi=110)
    plt.close()


def cos_plot(S):
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for k, ia in enumerate(('nla', 'halo', 'mixed')):
        ax = axs[k]
        for st in STATS:
            f = NUIS / f'{S}__{st}__{ia}' / 'data_samples_cos.npz'
            if not f.exists():
                continue
            x = np.load(f)['samples']
            S8 = x[:, 1] * np.sqrt(x[:, 0] / .3)
            H, xe, ye = np.histogram2d(x[:, 0], S8, bins=40, range=[[.15, .5], [.6, 1.0]])
            H = H.T / H.sum()
            ax.contour(.5 * (xe[1:] + xe[:-1]), .5 * (ye[1:] + ye[:-1]), H, levels=hpd_levels(H), colors=COL[st],
                       linewidths=[1, 1.8])
            ax.plot([], [], color=COL[st], label=f'{st}: Om {x[:, 0].mean():.3f}, S8 {S8.mean():.3f}+-{S8.std():.3f}')
        ax.set_xlabel(r'$\Omega_m$')
        ax.set_title(f'{S}, {ia} IA training', fontsize=9)
        ax.legend(fontsize=6.5, frameon=False, loc='lower left')
    axs[0].set_ylabel(r'$S_8$')
    fig.suptitle('Observed-data cosmology from nuisance-retaining compressors (exploratory)', fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT / f'mink_cos_{S}.png', dpi=120)
    plt.close()


def main():
    P, ia_nla, _, _ = sbim.params()
    sp = sbim.splits()
    lines = []
    for S in DATASETS:
        for ia in ('nla', 'halo', 'mixed'):
            rows = sbim.ia_mask(ia_nla, ia)
            m = np.zeros(rows.shape, bool)
            m[sp['npe_train']] = True
            post_plot(S, ia, P, m & rows, rows, lines)
            if ia != 'mixed':
                corner(S, ia)
        cos_plot(S)
    (OUT / 'mink_table.txt').write_text('\n'.join(lines) + '\n')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
