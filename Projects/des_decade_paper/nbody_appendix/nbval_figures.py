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


L1PAIR = ('flam_L1_m9_DMO_lc0_thick', 'flam_L1_m9_ip_DMO_lc0_thick')


def _style(ax, ylim=(-5, 5), xmin=30):
    for a in np.ravel(ax):
        a.set_xscale('log'); a.set_xlim(xmin, 2048)
        a.axhspan(-1, 1, color='0.9', zorder=0, lw=0)
        for y in (-2, 2):
            a.axhline(y, color='0.5', ls=':', lw=0.8, zorder=0)
        a.axhline(0, color='0.3', lw=0.6, zorder=0)
        a.set_ylim(*ylim)


def _legend_below(fig, ax, ncol=4, y=0.0):
    h, l = [], []
    for a in np.ravel(ax):
        for hh, ll in zip(*a.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, y), ncol=ncol, fontsize=6.5, frameon=False)


def fig_numerical(sample='DESY6', ref=REF, fname='nbody_numerical_accuracy'):
    """Fig. A1.  Row 1: each simulation over its own-cosmology, own-shell-layout EE2 theory (+ shot noise).
    Row 2: Gower St over the external references (same cosmology up to the audited differences) with 1-sigma sample
    variance, the shot-noise-model sensitivity (+-50%) and the FLAMINGO mass-resolution ladder (same phases)."""
    import matplotlib.pyplot as plt
    d, idx = load()
    ell = d['ell']
    by = {r['name']: r for r in idx['rows'] if r['sample'] == sample}
    fid = rows_of(idx, sample, lambda r: r['name'].startswith('fid_'))
    l2n = sorted(n for n in by if n.startswith('flam_L2p8_m9_DMO'))
    fig, ax = plt.subplots(2, 4, figsize=(7.2, 3.8), sharex=True, sharey='row', gridspec_kw=dict(hspace=0.08, wspace=0.06))
    for b in range(4):
        R = np.array([ratio(d, r, b, ref) for r in fid])
        mu, sd = R.mean(0), R.std(0, ddof=1)
        sem = sd/np.sqrt(len(R))
        fs = ratio(d, by['fs2'], b, ref)
        tw = ratio(d, by['twin_Flamingo_big'], b, ref)
        l2 = np.mean([ratio(d, by[n], b, ref) for n in l2n], 0)
        pr = np.mean([ratio(d, by[n], b, ref) for n in L1PAIR], 0)
        a = ax[0, b]
        a.fill_between(ell, 100*(mu - sem - 1), 100*(mu + sem - 1), color=COL['gower'], alpha=0.35, lw=0)
        a.plot(ell, 100*(mu - 1), color=COL['gower'], lw=1.4, label=f'Gower St Fiducial ({len(R)} boxes)')
        a.plot(ell, 100*(tw - 1), color=COL['gower'], lw=0.9, ls='--', label='Gower St FLAMINGO twin (1 box)')
        a.plot(ell, 100*(fs - 1), color=COL['flagship'], lw=1.2, label='Flagship 2')
        a.plot(ell, 100*(l2 - 1), color=COL['flamingo'], lw=1.2, label=f'FLAMINGO L2.8 DMO ({len(l2n)} lightcones)')
        a.plot(ell, 100*(pr - 1), color=COL['flamingo'], lw=0.9, ls='--', label='FLAMINGO L1 DMO (inverted-phase pair)')
        a = ax[1, b]
        g_f = mu/fs
        a.fill_between(ell, 100*(g_f - sd - 1), 100*(g_f + sd - 1), color=COL['flagship'], alpha=0.2, lw=0)
        lo = np.mean([resid_scaled(d, r, b, 0.5, ref) for r in fid], 0)/resid_scaled(d, by['fs2'], b, 0.5, ref)
        hi = np.mean([resid_scaled(d, r, b, 1.5, ref) for r in fid], 0)/resid_scaled(d, by['fs2'], b, 1.5, ref)
        a.fill_between(ell, 100*(lo - 1), 100*(hi - 1), facecolor='none', edgecolor=COL['flagship'], hatch='////',
                       lw=0, alpha=0.6, label='shot-noise model $\\pm 50\\%$')
        a.plot(ell, 100*(g_f - 1), color=COL['flagship'], lw=1.3, label='Gower St / Flagship 2')
        t_l = tw/l2
        a.fill_between(ell, 100*(t_l - sd - 1), 100*(t_l + sd - 1), color=COL['flamingo'], alpha=0.2, lw=0)
        a.plot(ell, 100*(t_l - 1), color=COL['flamingo'], lw=1.3, label='twin / FLAMINGO L2.8')
        m9 = ratio(d, by[L1PAIR[0]], b, ref)
        a.plot(ell, 100*(ratio(d, by['flam_L1_m10_DMO_lc0_thick'], b, ref)/m9 - 1), color='0.25', lw=1.0, ls='-.',
               label='FLAMINGO m10 / m9 ($8\\times$ particle mass)')
        a.plot(ell, 100*(ratio(d, by['flam_L1_m8_DMO_lc0_thick'], b, ref)/m9 - 1), color='0.25', lw=1.0, ls=':',
               label='FLAMINGO m8 / m9 ($8\\times$ finer)')
        sm = [r for r in idx['rows'] if r['sample'] == sample and r['name'].startswith('fidsmall_')]
        if len(sm) > 2:
            Rs = np.array([ratio(d, r, b, ref) for r in sm])
            sg = np.hypot(Rs.std(0, ddof=1)/np.sqrt(len(Rs)), sem)
            gs = Rs.mean(0)/mu
            a.fill_between(ell, 100*(gs - sg - 1), 100*(gs + sg - 1), color=COL['gower'], alpha=0.2, lw=0)
            a.plot(ell, 100*(gs - 1), color=COL['gower'], lw=1.3,
                   label=f'Gower St small / large boxes ({len(Rs)}; $6.4\\times$ finer)')
    _style(ax)
    for b in range(4):
        ax[0, b].set_title(f'bin {b + 1}', fontsize=9)
        ax[1, b].set_xlabel(r'$\ell$')
    ax[0, 0].set_ylabel(r'$C_\ell^{\rm sim}/C_\ell^{\rm th}-1$ [%]', fontsize=8)
    ax[1, 0].set_ylabel('ratio $-1$ [%]', fontsize=8)
    _legend_below(fig, ax, ncol=3)
    fig._nbval_files = _save(fig, fname, sample, idx)
    return fig


def resid_scaled(d, row, b, scale, ref=REF):
    pre = f'{row["name"]}|{row["sample"]}'
    m = auto(d[pre + '|meas'], row['pairs'], b)
    n = auto(d[pre + '|noise'], row['pairs'], b)
    t = auto(d[pre + f'|th|{ref}'], row['pairs'], b)
    return m/(t + scale*n)


def fig_audit(sample='DESY6', ref=REF, fname='nbody_twin_audit'):
    """Fig. A3: expected size of the non-resolution differences between Gower St and the external references, from the
    twin audit (twin_audit.py), against the observed ratios.  Thin lines: differences divided out by the
    own-cosmology / own-layout theory (shown for scale), thick: what remains."""
    import matplotlib.pyplot as plt
    d, idx = load()
    ell = d['ell']
    res, _ = _paths()
    th = np.load(res.parent/('twin_audit' + OPT['tag'])/'theory.npz')
    by = {r['name']: r for r in idx['rows'] if r['sample'] == sample}
    fid = rows_of(idx, sample, lambda r: r['name'].startswith('fid_'))
    l2n = sorted(n for n in by if n.startswith('flam_L2p8_m9_DMO'))
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.3), sharey=True, gridspec_kw=dict(wspace=0.06))
    for b in range(4):
        a = ax[b]
        R = np.array([ratio(d, r, b, ref) for r in fid])
        mu, sd = R.mean(0), R.std(0, ddof=1)
        a.fill_between(ell, -100*sd, 100*sd, color='0.8', lw=0, label='one realisation, $1\\sigma$')
        lo = np.mean([resid_scaled(d, r, b, 0.5, ref) for r in fid], 0)/mu
        hi = np.mean([resid_scaled(d, r, b, 1.5, ref) for r in fid], 0)/mu
        a.fill_between(ell, 100*(lo - 1), 100*(hi - 1), facecolor='none', edgecolor=COL['gower'], hatch='////', lw=0,
                       alpha=0.6, label='Gower shot-noise model $\\pm50\\%$')
        k = f'{sample}|'
        a.plot(ell, 100*(th[k + 'fs2_over_fid|ee2'][b] - 1), color=COL['flagship'], lw=0.8,
               label='Flagship 2 vs Fiducial cosmology (divided out)')
        a.plot(ell, 100*(th[k + 'flamingo_over_twin|ee2'][b] - 1), color=COL['flamingo'], lw=0.8,
               label='FLAMINGO vs twin cosmology + $\\nu$ species (divided out)')
        a.plot(ell, 100*(th[k + 'cb_over_tot|ee2'][b] - 1), color='0.5', lw=0.8, ls='--',
               label='cold-matter instead of total-matter source (avoided)')
        lay = ratio(d, by[L1PAIR[0]], b, ref)
        a.plot(ell, 100*(auto(d[f'{L1PAIR[0]}|{sample}|th|{ref}'], by[L1PAIR[0]]['pairs'], b) /
                         auto(d[f'{L1PAIR[0]}|{sample}|cont|{ref}'], by[L1PAIR[0]]['pairs'], b) - 1),
               color=COL['flamingo'], lw=0.8, ls='--', label='FLAMINGO thick low-$z$ shell (modelled)')
        a.plot(ell, 100*(ratio(d, by['flam_L1_m9_DMO_lc0_thin'], b, ref)/lay - 1), color=COL['flamingo'], lw=1.5,
               label='FLAMINGO thin / thick shells (modelling error)')
        a.plot(ell, 100*(th[k + 'heavynu_resp2|ee2'][b] - 1), color=COL['gower'], lw=1.5,
               label='Fiducial heavy-$\\nu$ force omission')
        fs = ratio(d, by['fs2'], b, ref)
        l2 = np.mean([ratio(d, by[n], b, ref) for n in l2n], 0)
        a.plot(ell, 100*(mu/fs - 1), color='k', lw=1.3, label='observed Gower St / Flagship 2')
        a.plot(ell, 100*(ratio(d, by['twin_Flamingo_big'], b, ref)/l2 - 1), color='k', lw=1.3, ls='--',
               label='observed twin / FLAMINGO L2.8')
        a.set_title(f'bin {b + 1}', fontsize=9)
        a.set_xlabel(r'$\ell$')
    _style(ax, ylim=(-5, 4), xmin=100)
    ax[0].set_ylabel('effect on $C_\\ell$ [%]', fontsize=8)
    _legend_below(fig, ax, ncol=3, y=-0.12)
    fig._nbval_files = _save(fig, fname, sample, idx)
    return fig


def fig_shotnoise(sample='DESY6', ref=REF, fname='nbody_shotnoise'):
    """Fig. A4 (diagnostic, not a prescription): Poisson shot noise and the resolution comparisons.
    Row 1: predicted Poisson noise as a fraction of the model, N/(C_th + N), per suite.
    Row 2: C_sim / (C_th + s N) - 1 for s = 0, 0.5, 1 (nominal) for the suite means.
    Row 3: Gower small (500 Mpc/h, 1000^3) / large (1250 Mpc/h, 1350^3) boxes and Gower / Flagship 2 for s = 0, 0.5, 1;
           grey: theory-level missing-mode effect, (C[P(k > 2pi/500)] / C[P(k > 2pi/1250)]) - 1 (same cosmology)."""
    import matplotlib.pyplot as plt
    d, idx = load()
    ell = d['ell']
    by = {r['name']: r for r in idx['rows'] if r['sample'] == sample}
    sel = lambda p: [r for r in idx['rows'] if r['sample'] == sample and r['name'].startswith(p)]
    suites = [('Gower St large (Fiducial, 1250 Mpc/h)', [r for r in sel('fid_') if r['name'].endswith('_big')], COL['gower'], '-'),
              ('Gower St small (Fiducial, 500 Mpc/h)', sel('fidsmall_'), '#74a9cf', '-'),
              ('Flagship 2', [by['fs2']], COL['flagship'], '-'),
              ('FLAMINGO L2.8 m9', sel('flam_L2p8_m9_DMO'), COL['flamingo'], '-'),
              ('FLAMINGO L1 m10', [by['flam_L1_m10_DMO_lc0_thick']], '0.35', '-.'),
              ('FLAMINGO L1 m8', [by['flam_L1_m8_DMO_lc0_thick']], '0.35', ':')]
    suites = [s for s in suites if s[1]]
    res, _ = _paths()
    thp = res.parent/('twin_audit' + OPT['tag'])/'theory.npz'
    th = np.load(thp) if thp.exists() else None
    fig, ax = plt.subplots(3, 4, figsize=(7.2, 5.6), sharex=True, gridspec_kw=dict(hspace=0.1, wspace=0.06))
    sty = {0.0: ':', 0.5: '--', 1.0: '-'}
    for b in range(4):
        for lab, rows, c, ls in suites:
            fr = np.mean([auto(d[f'{r["name"]}|{sample}|noise'], r['pairs'], b) /
                          (auto(d[f'{r["name"]}|{sample}|th|{ref}'], r['pairs'], b) +
                           auto(d[f'{r["name"]}|{sample}|noise'], r['pairs'], b)) for r in rows], 0)
            ax[0, b].plot(ell, 100*fr, color=c, ls=ls, lw=1.2, label=lab)
        for lab, rows, c, _ in suites[:4]:
            for s_, lsty in sty.items():
                m = np.mean([resid_scaled(d, r, b, s_, ref) for r in rows], 0)
                ax[1, b].plot(ell, 100*(m - 1), color=c, ls=lsty, lw=1.0 if s_ != 1 else 1.3,
                              label=f'{lab}' if s_ == 1 else None)
        big = [r for r in sel('fid_') if r['name'].endswith('_big')]
        sm = sel('fidsmall_')
        for s_, lsty in sty.items():
            mb = np.mean([resid_scaled(d, r, b, s_, ref) for r in big], 0)
            if sm:
                ms = np.mean([resid_scaled(d, r, b, s_, ref) for r in sm], 0)
                ax[2, b].plot(ell, 100*(ms/mb - 1), color=COL['gower'], ls=lsty, lw=1.3,
                              label='Gower small / large' if s_ == 1 else None)
            ax[2, b].plot(ell, 100*(mb/resid_scaled(d, by['fs2'], b, s_, ref) - 1), color=COL['flagship'], ls=lsty,
                          lw=1.0, label='Gower large / Flagship 2' if s_ == 1 else None)
        if th is not None and f'{sample}|boxcut500|ee2' in th.files:
            bc = th[f'{sample}|boxcut500|ee2'][b]/th[f'{sample}|boxcut1250|ee2'][b]
            ax[2, b].plot(ell, 100*(bc - 1), color='0.55', lw=1.0,
                          label=r'theory: modes $k<2\pi/500$ removed (Limber, 0 at $\ell>60$)')
        ax[0, b].set_title(f'bin {b + 1}', fontsize=9)
        ax[2, b].set_xlabel(r'$\ell$')
    for a in ax[0]:
        a.set_xscale('log'); a.set_xlim(30, 2048); a.set_yscale('log'); a.set_ylim(1e-3, 10)
    _style(ax[1:], ylim=(-5, 5))
    for r_ in range(3):
        for b in range(1, 4):
            ax[r_, b].set_yticklabels([])
    ax[0, 0].set_ylabel('$N_\\ell/(C_\\ell+N_\\ell)$ [%]', fontsize=8)
    ax[1, 0].set_ylabel('$C^{\\rm sim}/(C^{\\rm th}+sN)-1$ [%]', fontsize=8)
    ax[2, 0].set_ylabel('ratio $-1$ [%]', fontsize=8)
    from matplotlib.lines import Line2D
    extra = [Line2D([], [], color='k', ls=sty[s_], lw=1.1, label=f'$s={s_:g}$ of the Poisson noise') for s_ in sty]
    h, l = [], []
    for a in np.ravel(ax):
        for hh, ll in zip(*a.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h + extra, l + [e.get_label() for e in extra], loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=3,
               fontsize=6.5, frameon=False)
    fig._nbval_files = _save(fig, fname, sample, idx)
    return fig


def fig_flamingo(sample='DESY6', ref=REF, fname='nbody_flamingo_direct'):
    """Fig. A5: FLAMINGO DMO over EE2 directly (no Gower in the ratio).
    Row 1: C_sim / (C_th,own layout + N) - 1 for the 8 L2.8 lightcones (mean, band: lightcone scatter/sqrt(8), a lower
           bound: one box), L1 m9 and its inverted-phase partner, L1 m8 and m10 (same phases), L1 m9 thin z < 0.1 rebuild.
    Row 2: thick low-z shell: the same spectra over the continuous-n(z) Limber theory ('before', dashed: no shell
           correction) and over the own-layout theory ('after', solid); dotted: thin rebuild over its own layout.
    Row 3: map-level chain transfer T(l) - 1 from chain_transfer_test.py (Gaussian field with FLAMINGO shell spectra):
           NGP-4096 chain (FLAMINGO native, Gower) and the Flagship 2 NGP-8192 chain with / without pixwin(8192)^2."""
    import matplotlib.pyplot as plt
    d, idx = load()
    ell = d['ell']
    by = {r['name']: r for r in idx['rows'] if r['sample'] == sample}
    l2n = sorted(n for n in by if n.startswith('flam_L2p8_m9_DMO'))
    res, _ = _paths()
    trp = res.parent/'chain_transfer'/'transfer.npz'
    tr = np.load(trp) if trp.exists() else None

    def r_cont(n, b):
        row = by[n]; pre = f'{n}|{sample}'
        m = auto(d[pre + '|meas'], row['pairs'], b); nn = auto(d[pre + '|noise'], row['pairs'], b)
        return m/(auto(d[pre + f'|cont|{ref}'], row['pairs'], b) + nn)
    nrow = 3 if tr is not None else 2
    fig, ax = plt.subplots(nrow, 4, figsize=(7.2, 1.9*nrow + 0.4), sharex=True,
                           gridspec_kw=dict(hspace=0.1, wspace=0.06))
    G = COL['flamingo']
    for b in range(4):
        a = ax[0, b]
        L2 = np.array([ratio(d, by[n], b, ref) for n in l2n])
        mu, se = L2.mean(0), L2.std(0, ddof=1)/np.sqrt(len(L2))
        a.fill_between(ell, 100*(mu - se - 1), 100*(mu + se - 1), color=G, alpha=0.3, lw=0)
        a.plot(ell, 100*(mu - 1), color=G, lw=1.5, label=f'L2.8 m9 ({len(l2n)} lightcones)')
        for n, c, ls, lab in (('flam_L1_m9_DMO_lc0_thick', '#1f5f3a', '-', 'L1 m9'),
                              ('flam_L1_m9_ip_DMO_lc0_thick', '#1f5f3a', (0, (5, 1, 1, 1)), 'L1 m9, inverted phases'),
                              ('flam_L1_m8_DMO_lc0_thick', '0.2', ':', 'L1 m8'),
                              ('flam_L1_m10_DMO_lc0_thick', '0.2', '-.', 'L1 m10'),
                              ('flam_L1_m9_DMO_lc0_thin', '#7fc49a', '-', 'L1 m9, thin $z<0.1$ shells')):
            if n in by:
                a.plot(ell, 100*(ratio(d, by[n], b, ref) - 1), color=c, ls=ls, lw=1.0, label=lab)
        a = ax[1, b]
        Lc = np.array([r_cont(n, b) for n in l2n]).mean(0)
        a.plot(ell, 100*(Lc - 1), color=G, ls='--', lw=1.3, label='thick shells, continuous theory (before)')
        a.plot(ell, 100*(mu - 1), color=G, lw=1.5, label='thick shells, own-layout theory (after)')
        n9, nt = 'flam_L1_m9_DMO_lc0_thick', 'flam_L1_m9_DMO_lc0_thin'
        a.plot(ell, 100*(r_cont(n9, b) - 1), color='#1f5f3a', ls='--', lw=1.0)
        a.plot(ell, 100*(ratio(d, by[n9], b, ref) - 1), color='#1f5f3a', lw=1.0)
        a.plot(ell, 100*(ratio(d, by[nt], b, ref) - 1), color='#7fc49a', ls=':', lw=1.6,
               label='L1 m9 thin $z<0.1$ shells, own layout')
        a.plot(ell, 100*(r_cont(nt, b) - 1), color='#7fc49a', ls='--', lw=1.0)
        ax[0, b].set_title(f'bin {b + 1}', fontsize=9)
    if tr is not None:
        import json as _json
        lfull = np.arange(len(tr[[k for k in tr.files if k.endswith('|TA')][0]]))
        sm = lambda x: np.convolve(x, np.ones(41)/41, mode='same')
        js = _json.loads((trp.parent/'transfer.json').read_text())
        lsl = slice(30, 2020)
        for b, s_ in enumerate(sorted({k.split('|')[0] for k in tr.files}, key=lambda x: int(x[1:]))[:3]):
            a = ax[2, b]
            chi = js[f'shell{s_[1:]}']['chi']
            a.plot(lfull[lsl], 100*(sm(tr[f'{s_}|TA']) - 1)[lsl], color='0.1', lw=1.4,
                   label='Gaussian test: NGP-4096 chain (FLAMINGO native, Gower St)')
            a.plot(lfull[lsl], 100*(sm(tr[f'{s_}|TB']) - 1)[lsl], color=COL['flagship'], lw=1.2, ls='--',
                   label='Gaussian test: NGP-8192 chain (Flagship 2), pixwin(8192)$^2$ modelled')
            a.plot(lfull[lsl], 100*(sm(tr[f'{s_}|TB_nowin']) - 1)[lsl], color=COL['flagship'], lw=1.0, ls=':',
                   label='Gaussian test: NGP-8192 chain, pixwin(8192)$^2$ not modelled (v1)')
            a.text(0.04, 0.45, f'shell {s_[1:]}\n{chi[0]:.0f}-{chi[1]:.0f} Mpc', transform=a.transAxes, fontsize=7)
        a = ax[2, 3]
        hw_audit = Path('/pscratch/sd/m/mgatti/hydro_wl_mocks/audit')
        for sh, c in ((6, '#1f5f3a'), (40, '#7fc49a')):
            f = hw_audit/f'transfer_L1_m9_DMO_s{sh}.json'
            if f.exists():
                bands = _json.loads(f.read_text())[str(sh)]['bands']
                lc = [np.sqrt(x['l'][0]*x['l'][1]) for x in bands]
                a.plot(lc, [100*(x['B_over_A'] - 1) for x in bands], color=c, marker='o', ms=3, lw=1.0,
                       label=f'measured: NSIDE-2048 file chain / native (L1 m9 shell {sh})')
        a.text(0.04, 0.45, 'file chain used for\nL2.8, L1 m8/m10/m9-inv.', transform=a.transAxes, fontsize=7)
        for b in range(4):
            ax[2, b].set_xlabel(r'$\ell$')
        ax[2, 0].set_ylabel('map-chain transfer $-1$ [%]', fontsize=8)
    else:
        for b in range(4):
            ax[1, b].set_xlabel(r'$\ell$')
    _style(ax[:2], ylim=(-5, 5))
    if tr is not None:
        for a in ax[2]:
            a.set_xscale('log'); a.set_xlim(30, 2048); a.set_ylim(-0.6, 0.15)
            a.axhline(0, color='0.3', lw=0.6, zorder=0)
            a.axhline(-0.1, color='0.6', ls=':', lw=0.7, zorder=0)
    for r_ in range(nrow):
        for b in range(1, 4):
            ax[r_, b].set_yticklabels([])
    ax[0, 0].set_ylabel('FLAMINGO / EE2 $-1$ [%]', fontsize=8)
    ax[1, 0].set_ylabel('thick-shell correction\nFLAMINGO / EE2 $-1$ [%]', fontsize=8)
    _legend_below(fig, ax, ncol=3)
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


FAM_COL = {('wCDM', 'CLASS'): '#1b9e77', ('wCDM', 'TF'): '#66c2a5', ('w0waCDM', 'CLASS'): '#d95f02',
           ('w0waCDM', 'TF'): '#fc8d62', ('LCDM', 'TF'): '#7570b3', ('LCDM', 'CLASS'): '#a6a1d6'}
SPECIAL = ('fid_', 'fidsmall_', 'der_', 'twin_', 'fs2', 'flam_')


def family(row):
    """(model, neutrino convention) of a Gower parameter-space run (e.g. the Hypatia wCDM / w0waCDM boxes)."""
    c = row['cosmo']
    model = 'w0waCDM' if abs(c.get('wa', 0.)) > 0 else ('wCDM' if abs(c.get('w0', -1.) + 1) > 1e-9 else 'LCDM')
    return model, c.get('convention', '?')


def families(rows):
    out = {}
    for r in rows:
        if r['kind'] == 'gower' and not r['name'].startswith(SPECIAL):
            out.setdefault(family(r), []).append(r)
    return out


def family_band(d, rows, b, ref):
    R = np.array([x for x in (ratio(d, r, b, ref) for r in rows) if x is not None])
    if len(R) < 3:
        return None
    return np.percentile(R, 50, 0), np.percentile(R, 16, 0), np.percentile(R, 84, 0), len(R)


def fig_emulators(sample='DESY6', fname='nbody_emulator_accuracy'):
    import matplotlib.pyplot as plt
    d, idx = load()
    ell = d['ell']
    rows = [r for r in idx['rows'] if r['sample'] == sample]
    by = {r['name']: r for r in rows}
    fid = [r for r in rows if r['name'].startswith('fid_')]
    der = {s: [r for r in rows if r['name'].startswith(f'der_{s}_run')] for s in DER}
    fams = families(rows)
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
            for fk, frows in sorted(fams.items()):       # parameter-space families (Hypatia large boxes)
                fb = family_band(d, frows, b, ref)
                if fb is not None:
                    med, lo, hi, n = fb
                    c_ = FAM_COL.get(fk, '0.4')
                    a.fill_between(ell, 100*(lo - 1), 100*(hi - 1), color=c_, alpha=0.18, lw=0, zorder=2)
                    a.plot(ell, 100*(med - 1), color=c_, lw=1.2, zorder=3, label=f'{fk[0]} {fk[1]} ({n}, median, 68%)')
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
    _legend_below(fig, ax, ncol=4)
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
    for f in (fig_numerical(a.sample), fig_emulators(a.sample), fig_audit(a.sample), fig_shotnoise(a.sample), fig_flamingo(a.sample)):
        print('\n'.join(f._nbval_files))


# ------------------------------------------------------------------------------------------------ final Fig. (paper)
# broad bins: groups of the 21 measured log bands (uniform-l average = band-width-weighted mean of the bands)
BROAD = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10), (11, 12), (13, 14), (15,), (16,), (17,), (18,), (19,), (20,))
SUITE = dict(large=('Gower St, 1250 Mpc/h (200)', '#2a5d9f'), small=('Gower St, 500 Mpc/h ({n})', '#74a9cf'),
             fs2=('Flagship 2', '#d9822b'), l28=('FLAMINGO L2.8 m9 (8 lightcones)', '#3b8f5a'))
NOISE_CAL = {}      # (sample, suite) -> (4, nband) measured/analytic Poisson noise; filled by load_noise_cal()


def _widths():
    from nbval_conventions import EDGES
    return np.diff(EDGES).astype(float)


def rebin(x):
    """(..., 21 bands) -> (..., len(BROAD)) uniform-l averages."""
    w = _widths()
    return np.stack([(x[..., list(g)]*w[list(g)]).sum(-1)/w[list(g)].sum() for g in BROAD], -1)


def ell_broad(ell):
    w = _widths()
    return np.array([np.sum(ell[list(g)]*w[list(g)])/w[list(g)].sum() for g in BROAD])


def load_noise_cal(sample):
    """Per-run, per-bin Poisson-noise factors (actual low-z shell particle counts / expected), sn_counts.py; the
    actual-count Poisson model is validated against measured Poisson realisations of run 1 (sn_measure/sn_compare)."""
    res, _ = _paths()
    f = res.parent/'shot_noise_validation'/'noise_factors.json'
    NOISE_CAL.clear()
    if f.exists():
        for name, v in json.loads(f.read_text())['runs'].items():
            NOISE_CAL[(sample, name)] = np.asarray(v[sample])


def resid_broad(d, row, b, backend, noise_cal=None):
    pre = f'{row["name"]}|{row["sample"]}'
    p = row['pairs']
    k = pre + f'|th|{backend}'
    if k not in d.files:
        return None
    m, t, n = (auto(d[pre + s], p, b) for s in ('|meas', f'|th|{backend}', '|noise'))
    fac = NOISE_CAL.get((row['sample'], row['name'])) if noise_cal else None
    if fac is not None:
        n = n*fac[b]
    return rebin(m)/(rebin(t) + rebin(n))


def fig_final(sample='DESY6', fname='nbody_cl_validation'):
    """Final paper figure: rows EE2 / GokuEmu-W residuals of the suites (own cosmology + own shell layout + Poisson
    noise) and theory-normalised convergence ratios; broad log bins; ensemble-mean and single-realisation errors."""
    import matplotlib.pyplot as plt
    d, idx = load()
    load_noise_cal(sample)
    ell = ell_broad(d['ell'])
    by = {r['name']: r for r in idx['rows'] if r['sample'] == sample}
    large = [r for n, r in by.items() if n.startswith('fid_') and n.endswith('_big')]
    small = [r for n, r in by.items() if n.startswith('fidsmall_')]
    l28 = [r for n, r in by.items() if n.startswith('flam_L2p8_m9_DMO')]
    cal = lambda s: True
    plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6})
    fig, ax = plt.subplots(3, 4, figsize=(7.1, 5.4), sharex=True, gridspec_kw=dict(hspace=0.08, wspace=0.07))
    stats = {}
    for b in range(4):
        for r_, backend, lab in ((0, 'ee2:const', 'EE2'), (1, 'goku-W:const', 'GokuEmu-W')):
            a = ax[r_, b]
            L = np.array([resid_broad(d, r, b, backend, cal('large')) for r in large])
            mu, sd = L.mean(0), L.std(0, ddof=1)
            se = sd/np.sqrt(len(L))
            a.plot(ell, 100*(mu + sd - 1), color=SUITE['large'][1], lw=0.6, ls=':')
            a.plot(ell, 100*(mu - sd - 1), color=SUITE['large'][1], lw=0.6, ls=':')
            a.fill_between(ell, 100*(mu - se - 1), 100*(mu + se - 1), color=SUITE['large'][1], alpha=0.35, lw=0)
            a.plot(ell, 100*(mu - 1), color=SUITE['large'][1], lw=1.4, label=SUITE['large'][0])
            S = np.array([resid_broad(d, r, b, backend, cal('small')) for r in small])
            ms, ss = S.mean(0), S.std(0, ddof=1)/np.sqrt(len(S))
            a.fill_between(ell, 100*(ms - ss - 1), 100*(ms + ss - 1), color=SUITE['small'][1], alpha=0.35, lw=0)
            a.plot(ell, 100*(ms - 1), color=SUITE['small'][1], lw=1.4, label=SUITE['small'][0].format(n=len(S)))
            F = resid_broad(d, by['fs2'], b, backend)
            a.plot(ell, 100*(F - 1), color=SUITE['fs2'][1], lw=1.3, marker='o', ms=2.2, label=SUITE['fs2'][0])
            G = np.array([resid_broad(d, r, b, backend) for r in l28])
            mg, sg = G.mean(0), G.std(0, ddof=1)/np.sqrt(len(G))
            a.fill_between(ell, 100*(mg - sg - 1), 100*(mg + sg - 1), color=SUITE['l28'][1], alpha=0.3, lw=0)
            a.plot(ell, 100*(mg - 1), color=SUITE['l28'][1], lw=1.4, label=SUITE['l28'][0])
            stats[f'{lab}|bin{b + 1}'] = dict(large=(100*(mu - 1)).round(2).tolist(),
                                              large_sem=(100*se).round(2).tolist(),
                                              single_sd=(100*sd).round(2).tolist(),
                                              small=(100*(ms - 1)).round(2).tolist(),
                                              small_sem=(100*ss).round(2).tolist(),
                                              fs2=(100*(F - 1)).round(2).tolist(),
                                              l28=(100*(mg - 1)).round(2).tolist(),
                                              l28_lc_sem=(100*sg).round(2).tolist())
        a = ax[2, b]
        R = lambda rows, c: np.array([resid_broad(d, r, b, REF, c) for r in rows])
        L, S = R(large, cal('large')), R(small, cal('small'))
        q = L.mean(0)/S.mean(0)
        e = q*np.sqrt((L.std(0, ddof=1)/np.sqrt(len(L))/L.mean(0))**2 + (S.std(0, ddof=1)/np.sqrt(len(S))/S.mean(0))**2)
        a.fill_between(ell, 100*(q - e - 1), 100*(q + e - 1), color=SUITE['large'][1], alpha=0.35, lw=0)
        a.plot(ell, 100*(q - 1), color=SUITE['large'][1], lw=1.4,
               label='Gower St 1250 / 500 Mpc/h (6.4$\\times$ particle mass)')
        m9 = resid_broad(d, by['flam_L1_m9_DMO_lc0_thick'], b, REF)
        for n, ls, lab in (('flam_L1_m10_DMO_lc0_thick', '--', 'FLAMINGO L1 m10 / m9 (8$\\times$ particle mass)'),
                           ('flam_L1_m8_DMO_lc0_thick', ':', 'FLAMINGO L1 m8 / m9 (8$\\times$ finer)')):
            a.plot(ell, 100*(resid_broad(d, by[n], b, REF)/m9 - 1), color=SUITE['l28'][1], lw=1.3, ls=ls, label=lab)
        stats[f'ladder|bin{b + 1}'] = dict(large_over_small=(100*(q - 1)).round(2).tolist(),
                                           sig=(100*e).round(2).tolist(),
                                           m10_over_m9=(100*(resid_broad(d, by['flam_L1_m10_DMO_lc0_thick'], b, REF)
                                                             / m9 - 1)).round(2).tolist(),
                                           m8_over_m9=(100*(resid_broad(d, by['flam_L1_m8_DMO_lc0_thick'], b, REF)
                                                            / m9 - 1)).round(2).tolist())
        ax[0, b].set_title(f'bin {b + 1}', fontsize=8)
        ax[2, b].set_xlabel(r'$\ell$')
    for a in np.ravel(ax):
        a.set_xscale('log'); a.set_xlim(30, 2048)
        a.axhspan(-2, 2, color='0.95', zorder=0, lw=0); a.axhspan(-1, 1, color='0.88', zorder=0, lw=0)
        a.axhline(0, color='0.4', lw=0.5, zorder=0)
        a.set_ylim(-5, 5)
        a.tick_params(direction='in', which='both', top=True, right=True, labelsize=7)
    for r_ in range(3):
        for b in range(1, 4):
            ax[r_, b].set_yticklabels([])
    ax[0, 0].set_ylabel('$C_\\ell^{\\rm sim}/C_\\ell^{\\rm EE2}-1$ [%]')
    ax[1, 0].set_ylabel('$C_\\ell^{\\rm sim}/C_\\ell^{\\rm Goku\\text{-}W}-1$ [%]'.replace('\\text', '\\rm'))
    ax[2, 0].set_ylabel('ratio $-1$ [%]')
    from matplotlib.lines import Line2D
    h0, l0 = ax[0, 0].get_legend_handles_labels()
    h0.append(Line2D([], [], color=SUITE['large'][1], lw=0.6, ls=':'))
    l0.append('one 1250 Mpc/h realisation, $\\pm1\\sigma$')
    h2, l2 = ax[2, 0].get_legend_handles_labels()
    fig.legend(h0 + h2, l0 + l2, loc='upper center', bbox_to_anchor=(0.5, 0.035), ncol=2, fontsize=6.5,
               frameon=False, handlelength=2.2, columnspacing=1.5)
    fig._nbval_files = _save(fig, fname, sample, idx)
    res, _ = _paths()
    (res.parent/f'final_figure_numbers_{sample}.json').write_text(json.dumps(dict(ell=ell.round(1).tolist(),
                                                                                    noise_cal=bool(NOISE_CAL), **stats),
                                                                               indent=1))
    return fig


def fig_final2(sample='DESY6', fname='nbody_cl_validation'):
    """Final paper figure (simplified 2026-12-30): rows EE2 / GokuEmu-W; Gower St large-box fiducial mean (band:
    error of the 200-run mean), Flagship 2 (one full-sky realisation), FLAMINGO L2.8 m9 DMO (8 lightcones of one box;
    band: lightcone scatter / sqrt(8)).  Each spectrum over its own cosmology + own shell layout theory + its Poisson
    particle noise (Gower: actual low-z shell counts per run; Flagship 2 / FLAMINGO: n_bar x shell volume)."""
    import matplotlib.pyplot as plt
    d, idx = load()
    load_noise_cal(sample)
    ell = ell_broad(d['ell'])
    by = {r['name']: r for r in idx['rows'] if r['sample'] == sample}
    large = [r for n, r in by.items() if n.startswith('fid_') and n.endswith('_big')]
    l28 = [r for n, r in by.items() if n.startswith('flam_L2p8_m9_DMO')]
    plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6})
    fig, ax = plt.subplots(2, 4, figsize=(7.1, 3.7), sharex=True, gridspec_kw=dict(hspace=0.08, wspace=0.07))
    stats = {}
    for b in range(4):
        for r_, backend, lab in ((0, 'ee2:const', 'EE2'), (1, 'goku-W:const', 'GokuEmu-W')):
            a = ax[r_, b]
            L = np.array([resid_broad(d, r, b, backend, True) for r in large])
            mu, se = L.mean(0), L.std(0, ddof=1)/np.sqrt(len(L))
            a.fill_between(ell, 100*(mu - se - 1), 100*(mu + se - 1), color=SUITE['large'][1], alpha=0.35, lw=0)
            a.plot(ell, 100*(mu - 1), color=SUITE['large'][1], lw=1.4,
                   label=f'Gower St fiducial, 1250 Mpc/h ({len(L)} runs)')
            F = resid_broad(d, by['fs2'], b, backend)
            a.plot(ell, 100*(F - 1), color=SUITE['fs2'][1], lw=1.3, marker='o', ms=2.2, label='Flagship 2')
            G = np.array([resid_broad(d, r, b, backend) for r in l28])
            mg, sg = G.mean(0), G.std(0, ddof=1)/np.sqrt(len(G))
            a.fill_between(ell, 100*(mg - sg - 1), 100*(mg + sg - 1), color=SUITE['l28'][1], alpha=0.3, lw=0)
            a.plot(ell, 100*(mg - 1), color=SUITE['l28'][1], lw=1.4, label=f'FLAMINGO L2.8 DMO ({len(G)} lightcones)')
            stats[f'{lab}|bin{b + 1}'] = dict(large=(100*(mu - 1)).round(2).tolist(), large_sem=(100*se).round(2).tolist(),
                                              fs2=(100*(F - 1)).round(2).tolist(), l28=(100*(mg - 1)).round(2).tolist(),
                                              l28_lc_sem=(100*sg).round(2).tolist())
        ax[0, b].set_title(f'bin {b + 1}', fontsize=8)
        ax[1, b].set_xlabel(r'$\ell$')
    for a in np.ravel(ax):
        a.set_xscale('log'); a.set_xlim(30, 2048)
        a.axhspan(-2, 2, color='0.95', zorder=0, lw=0); a.axhspan(-1, 1, color='0.88', zorder=0, lw=0)
        a.axhline(0, color='0.4', lw=0.5, zorder=0)
        a.set_ylim(-5, 5)
        a.tick_params(direction='in', which='both', top=True, right=True, labelsize=7)
    for r_ in range(2):
        for b in range(1, 4):
            ax[r_, b].set_yticklabels([])
    ax[0, 0].set_ylabel('$C_\\ell^{\\rm sim}/C_\\ell^{\\rm EE2}-1$ [%]')
    ax[1, 0].set_ylabel('$C_\\ell^{\\rm sim}/C_\\ell^{\\rm Goku-W}-1$ [%]')
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.03), ncol=3, fontsize=6.8, frameon=False)
    fig._nbval_files = _save(fig, fname, sample, idx)
    res, _ = _paths()
    (res.parent/f'final_figure_numbers_{sample}.json').write_text(json.dumps(dict(ell=ell.round(1).tolist(), **stats),
                                                                               indent=1))
    return fig


def fig_direct_ratios(sample='DESY6', fname='nbody_direct_ratios'):
    """Internal diagnostic: theory-normalised double ratios, each simulation over its own theory first:
    Gower St fiducial mean / Flagship 2 (band: Gower error of mean (+) one-realisation scatter as FS2 variance proxy)
    and Gower FLAMINGO twin / FLAMINGO L2.8 mean (band: twin one-realisation scatter from the fiducial ensemble (+)
    L2.8 lightcone scatter / sqrt 8); twin / L1 m9 + inverted-phase pair mean as cross-check."""
    import matplotlib.pyplot as plt
    d, idx = load()
    load_noise_cal(sample)
    ell = ell_broad(d['ell'])
    by = {r['name']: r for r in idx['rows'] if r['sample'] == sample}
    large = [r for n, r in by.items() if n.startswith('fid_') and n.endswith('_big')]
    l28 = [r for n, r in by.items() if n.startswith('flam_L2p8_m9_DMO')]
    fig, ax = plt.subplots(1, 4, figsize=(7.1, 2.1), sharey=True, gridspec_kw=dict(wspace=0.07))
    out = {}
    for b in range(4):
        a = ax[b]
        L = np.array([resid_broad(d, r, b, REF, True) for r in large])
        mu, sd = L.mean(0), L.std(0, ddof=1)
        F = resid_broad(d, by['fs2'], b, REF)
        q = mu/F; e = np.sqrt(sd**2/len(L) + sd**2)/mu
        a.fill_between(ell, 100*(q*(1 - e) - 1), 100*(q*(1 + e) - 1), color=SUITE['fs2'][1], alpha=0.25, lw=0)
        a.plot(ell, 100*(q - 1), color=SUITE['fs2'][1], lw=1.4, marker='o', ms=2, label='Gower St fiducial / Flagship 2')
        tw = resid_broad(d, by['twin_Flamingo_big'], b, REF, False)
        G = np.array([resid_broad(d, r, b, REF) for r in l28])
        p = tw/G.mean(0); ep = np.sqrt(sd**2 + G.var(0, ddof=1)/len(G))/mu
        a.fill_between(ell, 100*(p*(1 - ep) - 1), 100*(p*(1 + ep) - 1), color=SUITE['l28'][1], alpha=0.25, lw=0)
        a.plot(ell, 100*(p - 1), color=SUITE['l28'][1], lw=1.4, label='Gower St twin / FLAMINGO L2.8 (8 lc)')
        pr = np.mean([resid_broad(d, by[n], b, REF) for n in L1PAIR], 0)
        a.plot(ell, 100*(tw/pr - 1), color=SUITE['l28'][1], lw=1.0, ls='--', label='Gower St twin / FLAMINGO L1 m9 pair')
        out[f'bin{b + 1}'] = dict(gower_over_fs2=(100*(q - 1)).round(2).tolist(), sig_fs2=(100*e).round(2).tolist(),
                                  twin_over_l28=(100*(p - 1)).round(2).tolist(), sig_l28=(100*ep).round(2).tolist(),
                                  twin_over_l1pair=(100*(tw/pr - 1)).round(2).tolist())
        a.set_title(f'bin {b + 1}', fontsize=8); a.set_xlabel(r'$\ell$')
        a.set_xscale('log'); a.set_xlim(30, 2048); a.set_ylim(-6, 6)
        a.axhspan(-2, 2, color='0.95', zorder=0, lw=0); a.axhspan(-1, 1, color='0.88', zorder=0, lw=0)
        a.axhline(0, color='0.4', lw=0.5, zorder=0)
        a.tick_params(direction='in', which='both', top=True, right=True, labelsize=7)
    ax[0].set_ylabel('double ratio $-1$ [%]')
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=6.8, frameon=False)
    fig._nbval_files = _save(fig, fname, sample, idx)
    res, _ = _paths()
    (res.parent/f'direct_ratios_{sample}.json').write_text(json.dumps(dict(ell=ell.round(1).tolist(), **out), indent=1))
    return fig
