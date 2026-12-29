#!/usr/bin/env python3
"""N-body accuracy appendix, stage 3: summary numbers and the two figures (also called from paper_figures.ipynb).

Fig. A1 (numerical accuracy at the fiducial cosmologies), DES Y6 bins 1-4 in columns:
  top    Gower St Fiducial ensemble (200 full-sky 1250 Mpc/h boxes) and Euclid Flagship 2, each over its own-shell-layout
         EuclidEmulator2 theory (+ shot noise); black: their double ratio (theory and emulator error cancel; same cosmology)
  bottom FLAMINGO DMO vs its PKDGRAV twin (Flamingo_big), each over own-layout theory: L1_m9_DMO with the thin z < 0.1
         rebuild, the L1_m9 + phase-inverted pair (thick), the 8 L2p8 lightcones (thick); black: twin / FLAMINGO pair mean
  bands: sample variance (1 sigma) of the plotted quantity; grey: +-1%, dotted +-2%
Fig. A2 (emulator accuracy across cosmology): sim / own-layout theory for EuclidEmulator2 and GokuNEmu-W, for every large
  box at NERSC (Fiducial, the 8 Omega_m / sigma_8 derivative cosmologies, the FLAMINGO and TNG twins, Flagship 2); grey
  band: k > k_max extrapolation bracket of the emulator (P/P_HMcode held vs boost held vs zero).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nbval_config as C                         # noqa: E402
from nbval_conventions import REFERENCE_BACKEND  # noqa: E402

REF = REFERENCE_BACKEND
OPT = dict(tag='', provisional=False, config=None)


def _paths():
    cfg = C.load(OPT['config'])
    return Path(C.need(cfg, 'workdir'))/('results' + OPT['tag']), Path(C.need(cfg, 'figdir'))


def _save(fig, fname, sample, idx):
    res, figdir = _paths()
    figdir.mkdir(parents=True, exist_ok=True)
    if OPT['provisional']:
        n = len({r['name'] for r in idx['rows'] if r['sample'] == sample})
        fig.text(0.5, 0.5, 'PROVISIONAL', fontsize=40, color='0.85', ha='center', va='center', rotation=20, zorder=-10,
                 alpha=0.5)
        fig.text(0.99, 0.005, f'provisional: {n} runs measured', fontsize=5, color='0.4', ha='right', va='bottom')
        fname += '_provisional'
    out = []
    for ext in ('pdf', 'png'):
        f = figdir/f'{fname}_{sample}.{ext}'
        fig.savefig(f, dpi=200, bbox_inches='tight')
        out.append(str(f))
    return out
COL = dict(gower='#2a5d9f', flagship='#d9822b', flamingo='#3b8f5a', double='#222222', goku='#8a4fa3', hm='#7f7f7f')


def load():
    res, _ = _paths()
    d = np.load(res/'bandpowers.npz')
    idx = json.loads((res/'index.json').read_text())
    return d, idx


def auto(arr, pairs, b):
    return arr[pairs.index([b, b])] if isinstance(pairs[0], list) else arr[pairs.index((b, b))]


def ratio(d, row, b, ref=REF):
    pre = f'{row["name"]}|{row["sample"]}'
    pairs = row['pairs']
    m = auto(d[pre + '|meas'], pairs, b)
    n = auto(d[pre + '|noise'], pairs, b)
    k = pre + f'|th|{ref}'
    if k not in d.files:
        return None
    t = auto(d[k], pairs, b)
    return m/(t + n)


def rows_of(idx, sample, pred):
    return [r for r in idx['rows'] if r['sample'] == sample and pred(r)]


def summary(sample='DESY6'):
    """Numbers quoted in the text: per bin, per l range, the mean residuals and their errors."""
    d, idx = load()
    ell = d['ell']
    out = {}
    fid = rows_of(idx, sample, lambda r: r['name'].startswith('fid_'))
    nb = 4
    for b in range(nb):
        R = np.array([ratio(d, r, b) for r in fid]) if fid else None
        res = {}
        if R is not None and len(R):
            res['fid_mean'] = R.mean(0).tolist(); res['fid_sig1'] = R.std(0, ddof=1).tolist()
            res['fid_n'] = len(R)
        for r in idx['rows']:
            if r['sample'] != sample or r['name'].startswith('fid_') or r['name'].startswith('der_'):
                continue
            x = ratio(d, r, b)
            if x is not None:
                res[r['name']] = x.tolist()
        out[f'bin{b + 1}'] = res
    out['ell'] = ell.tolist()
    return out


def fig_numerical(sample='DESY6', ref=REF, fname='nbody_numerical_accuracy'):
    import matplotlib.pyplot as plt
    d, idx = load()
    ell = d['ell']
    fid = rows_of(idx, sample, lambda r: r['name'].startswith('fid_'))
    by = {r['name']: r for r in idx['rows'] if r['sample'] == sample}
    fig, ax = plt.subplots(2, 4, figsize=(7.2, 3.6), sharex=True, sharey='row', gridspec_kw=dict(hspace=0.08, wspace=0.06))
    lsel = (ell >= 30)
    for b in range(4):
        R = np.array([ratio(d, r, b, ref) for r in fid])
        mu, sd = R.mean(0), R.std(0, ddof=1)
        a = ax[0, b]
        a.fill_between(ell, 100*(mu - sd/np.sqrt(len(R)) - 1), 100*(mu + sd/np.sqrt(len(R)) - 1), color=COL['gower'],
                       alpha=0.35, lw=0)
        a.plot(ell, 100*(mu - 1), color=COL['gower'], lw=1.3, label=f'Gower St ({len(R)} boxes)')
        if 'fs2' in by:
            f = ratio(d, by['fs2'], b, ref)
            a.fill_between(ell, 100*(f - sd - 1), 100*(f + sd - 1), color=COL['flagship'], alpha=0.18, lw=0)
            a.plot(ell, 100*(f - 1), color=COL['flagship'], lw=1.3, label='Flagship 2')
            dr = mu/f
            a.plot(ell, 100*(dr - 1), color=COL['double'], lw=1.0, ls='--', label='Gower St / Flagship 2')
        # bottom: FLAMINGO
        a = ax[1, b]
        sing = sd                                                  # single full-sky realisation, from the ensemble
        tw = ratio(d, by['twin_Flamingo_big'], b, ref) if 'twin_Flamingo_big' in by else None
        if tw is not None:
            a.fill_between(ell, 100*(tw - sing - 1), 100*(tw + sing - 1), color=COL['gower'], alpha=0.18, lw=0)
            a.plot(ell, 100*(tw - 1), color=COL['gower'], lw=1.3, label='Gower St twin')
        fl = [ratio(d, by[n], b, ref) for n in ('flam_L1_m9_DMO_lc0_thick', 'flam_L1_m9_ip_DMO_lc0_thick') if n in by]
        if fl:
            pm = np.mean(fl, 0)
            a.plot(ell, 100*(pm - 1), color=COL['flamingo'], lw=1.3, label=f'FLAMINGO L1 DMO ({len(fl)} phases)')
            a.fill_between(ell, 100*(pm - sing/np.sqrt(len(fl)) - 1), 100*(pm + sing/np.sqrt(len(fl)) - 1),
                           color=COL['flamingo'], alpha=0.25, lw=0)
            if tw is not None:
                a.plot(ell, 100*(tw/pm - 1), color=COL['double'], lw=1.0, ls='--', label='twin / FLAMINGO')
        th = ratio(d, by['flam_L1_m9_DMO_lc0_thin'], b, ref) if 'flam_L1_m9_DMO_lc0_thin' in by else None
        if th is not None:
            a.plot(ell, 100*(th - 1), color=COL['flamingo'], lw=0.9, ls=':', label='FLAMINGO L1 DMO, thin $z<0.1$')
        l2 = [ratio(d, by[n], b, ref) for n in by if n.startswith('flam_L2p8_m9_DMO')]
        if l2:
            l2 = np.array(l2)
            a.plot(ell, 100*(l2.mean(0) - 1), color=COL['flamingo'], lw=1.0, ls='-.', alpha=0.8,
                   label=f'FLAMINGO L2.8 DMO ({len(l2)} lightcones)')
    for a in ax.ravel():
        a.set_xscale('log'); a.set_xlim(30, 2048)
        a.axhspan(-1, 1, color='0.88', zorder=0, lw=0)
        for y in (-2, 2):
            a.axhline(y, color='0.5', ls=':', lw=0.8, zorder=0)
        a.axhline(0, color='0.3', lw=0.6, zorder=0)
        a.set_ylim(-5, 5)
    for b in range(4):
        ax[0, b].set_title(f'bin {b + 1}', fontsize=9)
        ax[1, b].set_xlabel(r'$\ell$')
    ax[0, 0].set_ylabel(r'$C_\ell^{\rm sim}/C_\ell^{\rm th}-1$ [%]', fontsize=8)
    ax[1, 0].set_ylabel(r'$C_\ell^{\rm sim}/C_\ell^{\rm th}-1$ [%]', fontsize=8)
    for r in range(2):
        ax[r, 3].legend(fontsize=5.5, loc='lower left', frameon=False)
    fig._nbval_files = _save(fig, fname, sample, idx)
    return fig


PAR_LAB = {'dom': r'$\Omega_{\rm m}$', 'dsigma8': r'$\sigma_8$'}
DER = ['dom_m2', 'dom_m', 'dom_p', 'dom_p2', 'dsigma8_m2', 'dsigma8_m', 'dsigma8_p', 'dsigma8_p2']
DER_COL = {'dom_m2': '#c6b3e0', 'dom_m': '#9a7cc6', 'dom_p': '#6e4aa8', 'dom_p2': '#45247a',
           'dsigma8_m2': '#f2c49b', 'dsigma8_m': '#e59a5a', 'dsigma8_p': '#c96e24', 'dsigma8_p2': '#8f4510'}


def der_label(s):
    par, step = s.rsplit('_', 1)
    return PAR_LAB[par] + ' ' + {'m2': '$-2\\Delta$', 'm': '$-\\Delta$', 'p': '$+\\Delta$', 'p2': '$+2\\Delta$'}[step]


def group_ratio(d, rows, b, ref):
    R = np.array([x for x in (ratio(d, r, b, ref) for r in rows) if x is not None])
    return (R.mean(0), R.std(0, ddof=1)/np.sqrt(len(R)), len(R)) if len(R) else (None, None, 0)


def extrap_bracket(d, row, b):
    """(lo, hi) of C_th(kext)/C_th(const) - 1 over the emulator k-extrapolation variants of `row` (EE2 and Goku-W)."""
    pre = f'{row["name"]}|{row["sample"]}'
    out = {}
    for emu in ('ee2', 'goku-W'):
        base = pre + f'|th|{emu}:const'
        if base not in d.files:
            continue
        t0 = auto(d[base], row['pairs'], b)
        v = [auto(d[pre + f'|th|{emu}:{k}'], row['pairs'], b)/t0 - 1 for k in ('hm', 'zero') if pre + f'|th|{emu}:{k}' in d.files]
        out[emu] = (np.min(v + [0*t0], 0), np.max(v + [0*t0], 0))
    return out


def response(d, rows_p, rows_m, b, ref):
    """Seed-matched response test: mean over seeds of (C_p/C_m)_sim / (C_p/C_m)_th (sample variance cancels)."""
    mp = {r['name'].split('_run')[1]: r for r in rows_p}
    mm = {r['name'].split('_run')[1]: r for r in rows_m}
    common = sorted(set(mp) & set(mm))
    x = []
    for s in common:
        a, c = ratio(d, mp[s], b, ref), ratio(d, mm[s], b, ref)
        if a is not None and c is not None:
            x.append(a/c)
    x = np.array(x)
    return (x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x)), len(x)) if len(x) > 1 else (None, None, 0)


def fig_emulators(sample='DESY6', fname='nbody_emulator_accuracy'):
    import matplotlib.pyplot as plt
    d, idx = load()
    ell = d['ell']
    rows = [r for r in idx['rows'] if r['sample'] == sample]
    by = {r['name']: r for r in rows}
    fid = [r for r in rows if r['name'].startswith('fid_')]
    der = {s: [r for r in rows if r['name'].startswith(f'der_{s}_run')] for s in DER}
    emus = [('ee2:const', 'EuclidEmulator2'), ('goku-W:const', 'GokuNEmu-W')]
    fig, ax = plt.subplots(3, 4, figsize=(7.2, 5.0), sharex=True, gridspec_kw=dict(hspace=0.08, wspace=0.06))
    for b in range(4):
        for r_, (ref, lab) in enumerate(emus):
            a = ax[r_, b]
            if fid:
                br = extrap_bracket(d, fid[0], b).get(ref.split(':')[0])
                if br is not None:
                    a.fill_between(ell, 100*br[0], 100*br[1], color='0.75', alpha=0.6, lw=0, zorder=1,
                                   label='$k>k_{\\rm max}$ extrapolation')
                mu, se, n = group_ratio(d, fid, b, ref)
                if mu is not None:
                    a.fill_between(ell, 100*(mu - se - 1), 100*(mu + se - 1), color=COL['gower'], alpha=0.3, lw=0, zorder=2)
                    a.plot(ell, 100*(mu - 1), color=COL['gower'], lw=1.4, zorder=3, label=f'Fiducial ({n})')
            for s in DER:
                mu, se, n = group_ratio(d, der[s], b, ref)
                if mu is not None:
                    a.plot(ell, 100*(mu - 1), color=DER_COL[s], lw=0.9, zorder=3,
                           label=der_label(s))
            for n_, c_, ls in (('twin_Flamingo_big', COL['flamingo'], '--'), ('twin_tng', COL['flamingo'], ':'),
                               ('fs2', COL['flagship'], '-')):
                if n_ in by:
                    x = ratio(d, by[n_], b, ref)
                    if x is not None:
                        a.plot(ell, 100*(x - 1), color=c_, ls=ls, lw=1.0, zorder=3,
                               label={'twin_Flamingo_big': 'FLAMINGO twin', 'twin_tng': 'TNG twin', 'fs2': 'Flagship 2'}[n_])
            if b == 0:
                a.set_ylabel(f'{lab}\n' + r'$C_\ell^{\rm sim}/C_\ell^{\rm th}-1$ [%]', fontsize=7.5)
        # response test
        a = ax[2, b]
        for (p_, m_, ls) in (('dom_p2', 'dom_m2', '-'), ('dsigma8_p2', 'dsigma8_m2', '-')):
            for ref, c_ in (('ee2:const', COL['gower']), ('goku-W:const', COL['goku'])):
                mu, se, n = response(d, der[p_], der[m_], b, ref)
                if mu is not None:
                    a.fill_between(ell, 100*(mu - se - 1), 100*(mu + se - 1), color=c_, alpha=0.25, lw=0)
                    a.plot(ell, 100*(mu - 1), color=c_, lw=1.1, ls='-' if 'dom' in p_ else '--',
                           label=('EE2' if 'ee2' in ref else 'Goku-W') + ', ' + PAR_LAB[p_.split('_')[0]])
        if b == 0:
            a.set_ylabel('response\n' + r'$\frac{(C_+/C_-)^{\rm sim}}{(C_+/C_-)^{\rm th}}-1$ [%]', fontsize=7.5)
    for a in ax.ravel():
        a.set_xscale('log'); a.set_xlim(30, 2048)
        a.axhspan(-1, 1, color='0.9', zorder=0, lw=0)
        for y in (-2, 2):
            a.axhline(y, color='0.5', ls=':', lw=0.8, zorder=0)
        a.axhline(0, color='0.3', lw=0.6, zorder=0)
    for r_ in range(3):
        for b in range(4):
            ax[r_, b].set_ylim(*((-6, 6) if r_ < 2 else (-3, 3)))
            if b:
                ax[r_, b].set_yticklabels([])
    for b in range(4):
        ax[0, b].set_title(f'bin {b + 1}', fontsize=9)
        ax[2, b].set_xlabel(r'$\ell$')
    ax[0, 3].legend(fontsize=4.8, loc='lower left', frameon=False, ncol=2)
    ax[2, 3].legend(fontsize=5.5, loc='lower left', frameon=False)
    fig._nbval_files = _save(fig, fname, sample, idx)
    return fig


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('sample', nargs='?', default='DESY6')
    ap.add_argument('--config', default=None)
    ap.add_argument('--tag', default='', help='results<tag> directory written by nbval_compare.py --tag')
    ap.add_argument('--provisional', action='store_true', help='watermark + _provisional file names')
    a = ap.parse_args()
    OPT.update(tag=a.tag, provisional=a.provisional, config=a.config)
    for f in (fig_numerical(a.sample), fig_emulators(a.sample)):
        print('\n'.join(f._nbval_files))
