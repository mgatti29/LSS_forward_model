#!/usr/bin/env python3
"""Tables + plots of the mass-definition comparison.  usage: report.py OUTROOT PLOTDIR"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                                 # noqa: E402

O, PD = Path(sys.argv[1]), Path(sys.argv[2])
PD.mkdir(parents=True, exist_ok=True)
S = dict(np.load(O/'spectra.npz'))
HM = json.loads((O/'hmf.json').read_text())
# expected cosmology factor vs FLAMINGO from the painter's own Y(M,z) x Tinker08 (ymom.py): E2 for yy, E1 for crosses
_E = json.loads((O/'ymom.json').read_text())['expected_vs_flamingo']
HF = {c: {'yy': [e['E2']]*5, 'yk': [e['E1']]*5} for c, e in _E.items()}
YM = json.loads((O/'ymom.json').read_text())['samples']
BANDS = ['100-300', '300-600', '600-1k', '1k-1.5k', '1.5k-2k']
STATS = [('yy', 'yy'), ('ykcmb', 'y x k_CMB'), ('yk2', 'y x WL2'), ('yk4', 'y x WL4')]
L = []


def get(name, st):
    return S.get(f'{name}|{st}')


def runs(cos):
    return sorted({k.split('|')[0].split('_')[3] for k in S if k.startswith(f'CG_cosmo_{cos}_')})


def cg(cos, md, st):
    v = [get(f'CG_cosmo_{cos}_{r}_{md}', st) for r in runs(cos)]
    v = [x for x in v if x is not None]
    return (np.mean(v, 0), np.std(v, 0, ddof=1)/np.sqrt(len(v)) if len(v) > 1 else 0*v[0], len(v)) if v else (None, None, 0)


def row(lbl, r, e=None):
    s = ' '.join(f'{x:6.3f}' for x in r)
    if e is not None and np.any(e > 0):
        s += '   +- ' + ' '.join(f'{x:5.3f}' for x in e)
    L.append(f'  {lbl:44s} {s}')


L.append('bands: ' + ' | '.join(BANDS) + '; NSIDE 1024 paints, FLAMINGO-fiducial painter parameters, z < 1.5')
for st, lab in STATS:
    L.append(f'== {lab}')
    ref = get('F_so_m13.7', st)
    if ref is None:
        continue
    L.append('  (a) same cut: painted mass M200c >= 10^13.7; ratio to FLAMINGO native SOAP M200c painted')
    for n in ('F_conv_m13.7', 'F_fofas_m13.7', 'B_so_m13.7', 'B_conv_m13.7', 'B_fofas_m13.7'):
        if get(n, st) is not None:
            row(n + ' / F_so', get(n, st)/ref)
    for cos in ('066206', '047676', '120802'):
        hf = np.array(HF[cos]['yy' if st == 'yy' else 'yk'])
        for md in ('conv_m13.7', 'fofas_m13.7'):
            m, e, n = cg(cos, md, st)
            if m is not None:
                row(f'CG {cos} {md} (n={n}) / F_so / E', m/ref/hf, e/ref/hf)
    L.append('  (b) within-simulation: FoF-as-M200c / converted (same cut 13.7 on painted mass)')
    for a, b in (('F_fofas_m13.7', 'F_conv_m13.7'), ('B_fofas_m13.7', 'B_conv_m13.7'), ('B_so_m13.7', 'B_conv_m13.7')):
        if get(a, st) is not None and get(b, st) is not None:
            row(f'{a} / {b}', get(a, st)/get(b, st))
    for cos in ('066206', '047676', '120802'):
        m1, _, _ = cg(cos, 'fofas_m13.7', st)
        m2, _, _ = cg(cos, 'conv_m13.7', st)
        if m1 is not None and m2 is not None:
            row(f'CG {cos} fofas / conv', m1/m2)
    if st == 'yy' and get('F_hydro', 'yy') is not None:
        L.append('  (c) production-like selections vs FLAMINGO hydro y (z < 1.5, all gas)')
        for n in ('F_conv_prod', 'F_so_prod', 'F_fofas_prod'):
            if get(n, st) is not None:
                row(n + ' / hydro', get(n, st)/get('F_hydro', st))
        for cos in ('066206', '047676', '120802'):
            hf = np.array(HF[cos]['yy'])
            m, e, n = cg(cos, 'conv_prod', st)
            if m is not None:
                row(f'CG {cos} conv_prod (n={n}) / hydro / E', m/get('F_hydro', st)/hf, e/get('F_hydro', st)/hf)
    if st == 'ykcmb' and get('F_hydro', 'ykcmb') is not None:
        L.append('  (c) production-like vs FLAMINGO hydro y x DMO kappa_CMB')
        for n in ('F_conv_prod', 'F_so_prod'):
            if get(n, st) is not None:
                row(n + ' / hydro', get(n, st)/get('F_hydro', st))

# ------------------------------------------------------------------ catalogue moments
L.append('== catalogue moments with the painter Y(M,z), M_painted >= 10^13.7, 0.1 <= z < 1.5, ratio to Tinker08 x Y')
for k, v in YM.items():
    L.append(f'  {k:26s} sumY/T08 {v["S1_over_T08"]:.3f}   sumY^2/T08 {v["S2_over_T08"]:.3f}')
L.append('  expected (T08 x Y) relative to FLAMINGO: ' + ', '.join(f'{c}: E1 {e["E1"]:.3f} E2 {e["E2"]:.3f}' for c, e in _E.items()))

# ------------------------------------------------------------------ HMF tables
L.append('== halo mass function / Tinker08 (painted-mass definition), bins log M ' +
         ' '.join(f'{a:.2f}' for a in [13.7, 13.9, 14.1, 14.3, 14.5, 14.75, 15.0]))
for zk in ('0.1-0.5', '0.5-1.0', '1.0-1.5'):
    L.append(f'  z {zk}')
    for name in HM:
        b = HM[name]['bins'][zk]
        for md in ('so', 'conv', 'fof'):
            if md in b:
                th = np.array(b['w13'] if md == 'fof' else b['t08'])
                r = np.array(b[md])/th
                L.append(f'    {name:18s} {md:4s}/{"W13" if md == "fof" else "T08"} ' + ' '.join(f'{x:5.2f}' for x in r)
                         + f'   (N {sum(b[md])})')

# ------------------------------------------------------------------ dY/dlogM
L.append('== d<y>/dlog10M ratio to Tinker08 x Y(M,z) theory, painted mass (same bins)')
for zk in ('0.1-0.5', '0.5-1.0', '1.0-1.5'):
    L.append(f'  z {zk}')
    for name in HM:
        d = HM[name]['dYdlogM'].get(zk, {})
        for md in ('so', 'conv', 'fof'):
            if md in d:
                L.append(f'    {name:18s} {md:4s} ' + ' '.join(f'{x:5.2f}' for x in np.array(d[md])/np.array(d['t08'])))
txt = '\n'.join(L)
(O/'summary.txt').write_text(txt + '\n')
print(txt)

# ------------------------------------------------------------------ plots
lmc = 0.5*(np.array([13.7, 13.9, 14.1, 14.3, 14.5, 14.75, 15.0]) + np.array([13.9, 14.1, 14.3, 14.5, 14.75, 15.0, 15.5]))
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
sty = {'F': ('k', 'FLAMINGO'), 'F_soap': ('k', 'FLAMINGO'), 'B': ('tab:blue', 'Big_SO twin')}
for i, zk in enumerate(('0.1-0.5', '0.5-1.0', '1.0-1.5')):
    for name, r in HM.items():
        b = r['bins'][zk]
        if name.startswith('CG_'):
            c = {'066206': 'tab:green', '047676': 'tab:orange', '120802': 'tab:red'}[name.split('_')[2]]
            lab = f"CG {name.split('_')[2]} (Om {r['Om']:.2f})" if name.endswith('_r0') else None
        else:
            c, lab = sty[name][0], sty[name][1]
        for md, ls in (('so', '-'), ('conv', '--'), ('fof', ':')):
            if md in b:
                th = np.array(b['w13'] if md == 'fof' else b['t08'])
                ax[i].plot(lmc, np.array(b[md])/th, ls, color=c, lw=1.2, alpha=0.8,
                           label=(f'{lab} {md}' if lab and md in ('so', 'conv') and (name != 'F' or md == 'conv') else None))
    ax[i].axhline(1, color='gray', lw=0.5)
    ax[i].set_title(f'z {zk}'); ax[i].set_xlabel('log10 M [Msun]'); ax[i].set_ylim(0.5, 2.5)
ax[0].set_ylabel('N / theory (SO, conv: T08 200c; FoF dotted: W13)')
ax[2].legend(fontsize=6)
fig.tight_layout(); fig.savefig(PD/'hmf_vs_theory.png', dpi=90)

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
x = np.arange(5)
for i, (st, lab) in enumerate(STATS[:3]):
    ref = get('F_so_m13.7', st)
    if ref is None:
        continue
    for n, c, ls in (('F_conv_m13.7', 'k', '--'), ('F_fofas_m13.7', 'k', ':'), ('B_so_m13.7', 'tab:blue', '-'),
                     ('B_conv_m13.7', 'tab:blue', '--'), ('B_fofas_m13.7', 'tab:blue', ':')):
        if get(n, st) is not None:
            ax[i].plot(x, get(n, st)/ref, ls, color=c, label=n)
    for cos, c in (('066206', 'tab:green'), ('047676', 'tab:orange'), ('120802', 'tab:red')):
        hf = np.array(HF[cos]['yy' if st == 'yy' else 'yk'])
        for md, ls in (('conv_m13.7', '--'), ('fofas_m13.7', ':')):
            m, e, n = cg(cos, md, st)
            if m is not None:
                ax[i].errorbar(x, m/ref/hf, e/ref/hf, ls=ls, color=c, label=f'CG {cos} {md} /E')
    ax[i].axhline(1, color='gray', lw=0.5); ax[i].set_xticks(x, BANDS, fontsize=7); ax[i].set_title(lab + ' / FLAMINGO SOAP M200c')
    ax[i].set_yscale('log'); ax[i].set_ylim(0.5, 4)
ax[0].legend(fontsize=5.5)
fig.tight_layout(); fig.savefig(PD/'spectra_ratio_m13p7.png', dpi=90)

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for i, zk in enumerate(('0.1-0.5', '0.5-1.0', '1.0-1.5')):
    for name, r in HM.items():
        d = r['dYdlogM'].get(zk, {})
        if not d:
            continue
        if name.startswith('CG_') and not name.endswith('_r0'):
            continue
        c = {'F': 'k', 'F_soap': 'k', 'B': 'tab:blue'}.get(name) or {'066206': 'tab:green', '047676': 'tab:orange',
                                                                       '120802': 'tab:red'}[name.split('_')[2]]
        for md, ls in (('so', '-'), ('conv', '--'), ('fof', ':')):
            if md in d:
                ax[i].plot(lmc, d[md], ls, color=c, label=f'{name} {md}')
        if name in ('F', 'CG_cosmo_066206_r0', 'CG_cosmo_047676_r0', 'CG_cosmo_120802_r0'):
            ax[i].plot(lmc, d['t08'], '-', color=c, lw=3, alpha=0.25)
    ax[i].set_yscale('log'); ax[i].set_title(f'z {zk} (thick: T08 x Y(M,z))'); ax[i].set_xlabel('log10 M200c (painted)')
ax[0].set_ylabel('d<y>/dlog10 M'); ax[2].legend(fontsize=5)
fig.tight_layout(); fig.savefig(PD/'dYdlogM.png', dpi=90)

T = json.loads((O/'shift_theory.json').read_text())
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
for i, z in enumerate(('0.3', '0.75', '1.25')):
    om = [T[k]['Om'] for k in T]
    for j, (lm, mk) in enumerate(zip((13.75, 14.25, 14.75), 'os^')):
        ax[i].scatter(om, [T[k][z]['prod'][j] for k in T], marker=mk, color='tab:red', label=f'production, logM {lm}')
        ax[i].scatter(om, [T[k][z]['am_W13_T08'][j] for k in T], marker=mk, facecolor='none', edgecolor='k',
                      label=f'W13->T08 abundance match, {lm}')
    ax[i].set_title(f'z = {z}'); ax[i].set_xlabel('Omega_m')
ax[0].set_ylabel('log10 M200c/M_FoF'); ax[0].legend(fontsize=6)
fig.tight_layout(); fig.savefig(PD/'shift_vs_omegam.png', dpi=90)
print('plots in', PD)
