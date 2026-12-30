#!/usr/bin/env python3
"""N-body accuracy appendix: cosmology dependence of the emulator residuals (pilot, 2026-12-30).

Every Gower St large box outside the fiducial ensemble (NERSC: LCDM Omega_m / sigma_8 derivative runs; Hypatia: the
wCDM / w0waCDM boxes, TF and CLASS neutrino prescriptions) is compared with its own-cosmology, own-shell-layout theory
(+ Poisson particle noise), exactly as the fiducial figure:  R = C_sim / (C_th + N) - 1, rebinned to broad log bins.
A run enters a backend only when its cosmology lies inside that emulator's validated domain: nbval_compare.py writes no
theory for out-of-domain cosmologies (nbval_theory raises DomainError), so they are simply absent from that row.

Outputs (figdir): nbody_cosmo_spectra_<sample>, nbody_cosmo_trends_<sample>; workdir: cosmo_trends_<sample>.json
Error convention: every point is one realisation; its error bar is the single-realisation scatter of the same quantity
over the 200-run fiducial ensemble (cosmic variance at the fiducial cosmology, used as the variance proxy).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nbval_figures as F                         # noqa: E402

BACKENDS = (('ee2:const', 'EE2'), ('goku-W:const', 'GokuEmu-W'))
# broad-bin groups (indices into nbval_figures.BROAD centres 42 ... 1861)
BANDS = (('l300_700', (4, 5, 6), r'$300<\ell<750$'), ('l750_2048', (7, 8, 9, 10, 11), r'$750<\ell<2048$'))
PARS = (('Omega_m', r'$\Omega_{\rm m}$'), ('sigma8', r'$\sigma_8$'), ('w0', r'$w_0$'), ('wa', r'$w_a$'),
        ('m_nu', r'$\Sigma m_\nu$ [eV]'))
GROUP_STYLE = {('LCDM', 'CLASS'): ('#7570b3', 's', r'$\Lambda$CDM CLASS ($\Omega_{\rm m}$, $\sigma_8$ steps)'),
               ('LCDM', 'TF'): ('#a6a1d6', 's', r'$\Lambda$CDM TF'),
               ('wCDM', 'CLASS'): ('#1b9e77', 'o', 'wCDM CLASS'), ('wCDM', 'TF'): ('#66c2a5', 'D', 'wCDM TF'),
               ('w0waCDM', 'CLASS'): ('#d95f02', 'o', r'$w_0w_a$CDM CLASS'),
               ('w0waCDM', 'TF'): ('#fc8d62', 'D', r'$w_0w_a$CDM TF')}
EXCLUDE = ('fid_', 'fidsmall_', 'twin_', 'fs2', 'flam_')


def sigma8_of(c, cache):
    """Linear total-matter sigma_8 (CAMB, z=0) of a row cosmology; TF runs carry the simulation's dSigma8."""
    if 'sigma8_sim' in c:
        return float(c['sigma8_sim'])
    key = json.dumps({k: c[k] for k in ('h', 'Omega_b', 'Omega_cb', 'Omega_nu', 'As', 'n_s', 'w0', 'wa')}, sort_keys=True)
    if key not in cache:
        import camb
        import nbval_theory as T
        p = T.camb_params(c, kmax=10.)
        cache[key] = float(camb.get_results(p).get_sigma8_0())
    return cache[key]


def incomplete(npz):
    """Steps listed as missing by the measurement (density_source.missing): an incomplete lightcone is excluded."""
    try:
        m = json.loads(str(np.load(npz, allow_pickle=False)['meta']))
    except Exception:
        return []
    return list(m.get('density_source', {}).get('missing', []) or [])


def baseline(out, key, ix=None):
    """Mean of the LCDM CLASS derivative boxes (production neutrino set-up: 1 ncdm, degeneracy 3) and the scatter of
    that mean; per broad bin, or band-averaged with ix."""
    Y = [np.array(e['resid'][key]) for e in out['runs'] if e['name'].startswith('der_') and key in e['resid']]
    if len(Y) < 3:
        return None
    Y = np.array(Y) if ix is None else np.array([band_mean(y, ix) for y in Y])
    return Y.mean(0), Y.std(0, ddof=1)/np.sqrt(len(Y)), len(Y)


def band_mean(x, idx):
    return float(np.mean([x[i] for i in idx]))


def collect(sample):
    d, idx = F.load()
    F.load_noise_cal(sample)
    res, _ = F._paths()
    cfile = res/'sigma8_cache.json'
    cache = json.loads(cfile.read_text()) if cfile.exists() else {}
    rows = [r for r in idx['rows'] if r['sample'] == sample and r['kind'] == 'gower']
    fid = [r for r in rows if r['name'].startswith('fid_') and r['name'].endswith('_big')]
    var, bad = [], []
    for r in rows:
        if r['name'].startswith(EXCLUDE):
            continue
        miss = incomplete(res.parent/'out'/f"{r['name']}.npz")
        (bad if miss else var).append(r if not miss else dict(name=r['name'], missing=miss))
    out = dict(fid={}, runs=[], excluded=bad)
    for be, _ in BACKENDS:
        for b in range(4):
            R = np.array([F.resid_broad(d, r, b, be, True) for r in fid]) - 1
            out['fid'][f'{be}|{b}'] = dict(mean=R.mean(0).tolist(), sd=R.std(0, ddof=1).tolist(),
                                           band={k: (float(np.mean([band_mean(x, ix) for x in R])),
                                                     float(np.std([band_mean(x, ix) for x in R], ddof=1)))
                                                 for k, ix, _ in BANDS})
    for r in var:
        c = r['cosmo']
        e = dict(name=r['name'], site=r.get('site', 'nersc'), group=list(F.family(r)),
                 pars=dict(Omega_m=c['Omega_m'], sigma8=sigma8_of(c, cache), w0=c.get('w0', -1.), wa=c.get('wa', 0.),
                           m_nu=c.get('m_nu', np.nan), h=c['h'], n_s=c['n_s'], Omega_b=c['Omega_b']),
                 resid={}, out_of_domain=sorted(r.get('errors', {})))
        for be, _ in BACKENDS:
            for b in range(4):
                x = F.resid_broad(d, r, b, be, False)
                if x is not None:
                    e['resid'][f'{be}|{b}'] = (x - 1).tolist()
        out['runs'].append(e)
    cfile.write_text(json.dumps(cache, indent=1))
    return d, out


def trends(out):
    """Weighted single-parameter linear fits of the band residual against each parameter, per backend / bin / band,
    over all non-fiducial runs inside the backend's domain (and separately per neutrino convention).  sigma per run =
    fiducial single-realisation scatter.  Pilot: few runs, parameters correlated; read slopes as indicative."""
    T = {}
    for be, _ in BACKENDS:
        for b in range(4):
            key = f'{be}|{b}'
            fb = out['fid'][key]['band']
            for bk, ix, _ in BANDS:
                for conv in ('all', 'CLASS', 'TF'):
                    sel = [e for e in out['runs'] if key in e['resid'] and (conv == 'all' or e['group'][1] == conv)]
                    if len(sel) < 4:
                        continue
                    y = np.array([band_mean(e['resid'][key], ix) for e in sel])
                    s = fb[bk][1]
                    bl = baseline(out, key, ix)
                    ent = dict(n=len(sel), mean=float(y.mean()), sem=float(s/np.sqrt(len(sel))), fid_mean=fb[bk][0],
                               sigma_run=s, chi2_vs_fid=float(np.sum(((y - fb[bk][0])/s)**2)), dof=len(sel),
                               deriv_baseline=None if bl is None else [float(bl[0]), float(bl[1]), bl[2]])
                    for grp in sorted({tuple(e['group']) for e in sel}):
                        yg = np.array([band_mean(e['resid'][key], ix) for e in sel if tuple(e['group']) == grp])
                        ent['group|' + '/'.join(grp)] = dict(n=len(yg), mean=float(yg.mean()), sem=float(s/np.sqrt(len(yg))),
                                                            minus_deriv=None if bl is None else float(yg.mean() - bl[0]))
                    for p, _ in PARS:
                        x = np.array([e['pars'][p] for e in sel], float)
                        if not np.all(np.isfinite(x)) or np.ptp(x) < 1e-9:
                            continue
                        X = np.vstack([np.ones_like(x), x - x.mean()]).T
                        cov = np.linalg.inv(X.T @ X)*s**2
                        beta = cov @ X.T @ y/s**2
                        ent[p] = dict(slope=float(beta[1]), err=float(np.sqrt(cov[1, 1])),
                                      z=float(beta[1]/np.sqrt(cov[1, 1])), range=[float(x.min()), float(x.max())],
                                      delta_over_range=float(beta[1]*np.ptp(x)))
                    T[f'{key}|{bk}|{conv}'] = ent
    return T


def _style_group(e):
    return GROUP_STYLE.get(tuple(e['group']), ('0.5', 'x', '/'.join(e['group'])))


def fig_cosmo_spectra(sample='DESY6', fname='nbody_cosmo_spectra'):
    """Residual spectra of every non-fiducial large box (one realisation each), coloured by family / neutrino
    prescription, over the fiducial-ensemble mean +- single-realisation scatter (grey)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    d, out = collect(sample)
    ell = F.ell_broad(d['ell'])
    plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6})
    fig, ax = plt.subplots(2, 4, figsize=(7.1, 3.9), sharex=True, sharey=True,
                           gridspec_kw=dict(hspace=0.08, wspace=0.07))
    seen = {}
    for r_, (be, lab) in enumerate(BACKENDS):
        for b in range(4):
            a = ax[r_, b]
            f = out['fid'][f'{be}|{b}']
            m, s = 100*np.array(f['mean']), 100*np.array(f['sd'])
            a.fill_between(ell, m - s, m + s, color='0.8', lw=0, zorder=0)
            a.plot(ell, m, color='0.35', lw=1.0, zorder=1)
            bl = baseline(out, f'{be}|{b}')
            if bl is not None:
                a.plot(ell, 100*bl[0], color='k', lw=1.0, ls=':', zorder=4)
            n = 0
            for e in out['runs']:
                k = f'{be}|{b}'
                if k not in e['resid']:
                    continue
                col, mk, gl = _style_group(e)
                ls = '-' if e['group'][1] == 'CLASS' else '--'
                a.plot(ell, 100*np.array(e['resid'][k]), color=col, lw=0.7, ls=ls, alpha=0.85, zorder=2)
                seen[gl] = (col, ls)
                n += 1
            a.axhspan(-1, 1, color='0.93', zorder=-1, lw=0)
            a.axhline(0, color='k', lw=0.4)
            a.set_xscale('log')
            a.set_xlim(30, 2048)
            a.set_ylim(-6, 6)
            a.text(0.04, 0.93, f'{lab}, bin {b + 1}  (n={n})', transform=a.transAxes, fontsize=6.5, va='top')
            if b == 0:
                a.set_ylabel(r'$C_\ell^{\rm sim}/(C_\ell^{\rm th}+N)-1$ [%]')
            if r_ == 1:
                a.set_xlabel(r'$\ell$')
    h = [Line2D([], [], color='0.35', lw=1.0, label=r'fiducial mean $\pm$ single-run scatter (200)'),
         Line2D([], [], color='k', ls=':', lw=1.0, label=r'mean of $\Lambda$CDM derivative boxes (1 ncdm, deg 3)')]
    h += [Line2D([], [], color=c, ls=ls, lw=0.9, label=gl) for gl, (c, ls) in seen.items()]
    fig.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=6.5)
    files = F._save(fig, fname, sample, dict(rows=[]))
    plt.close(fig)
    return files


def fig_cosmo_trends(sample='DESY6', fname='nbody_cosmo_trends', band='l750_2048'):
    """Band-averaged residual of each non-fiducial run against Omega_m, sigma_8, w0, wa, sum m_nu; rows (backend x
    bin 1 / bin 4); grey: fiducial mean +- single-realisation scatter; error bars: the same scatter."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    d, out = collect(sample)
    T = trends(out)
    ix = dict((k, i) for k, i, _ in BANDS)[band]
    blab = dict((k, l) for k, _, l in BANDS)[band]
    plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6})
    combos = [(be, lab, b) for be, lab in BACKENDS for b in (0, 3)]
    fig, ax = plt.subplots(len(combos), len(PARS), figsize=(7.1, 1.45*len(combos) + 0.6), sharey='row', sharex='col',
                           gridspec_kw=dict(hspace=0.1, wspace=0.08))
    seen = {}
    for i, (be, lab, b) in enumerate(combos):
        key = f'{be}|{b}'
        fm, fs = out['fid'][key]['band'][band]
        for j, (p, pl) in enumerate(PARS):
            a = ax[i, j]
            a.axhspan(100*(fm - fs), 100*(fm + fs), color='0.85', lw=0, zorder=0)
            a.axhline(100*fm, color='0.35', lw=0.8, zorder=1)
            bl = baseline(out, key, ix)
            if bl is not None:
                a.axhline(100*bl[0], color='k', lw=0.8, ls=':', zorder=1)
            a.axhline(0, color='k', lw=0.4)
            for e in out['runs']:
                if key not in e['resid']:
                    continue
                col, mk, gl = _style_group(e)
                y = 100*band_mean(e['resid'][key], ix)
                a.errorbar(e['pars'][p], y, yerr=100*fs, fmt=mk, ms=2.5, alpha=0.8, color=col, mfc=col if e['group'][1] == 'CLASS'
                           else 'white', mew=0.8, elinewidth=0.5, capsize=0, zorder=3)
                seen[gl] = (col, mk, e['group'][1])
            t = T.get(f'{key}|{band}|all', {}).get(p)
            if t:
                a.text(0.96, 0.06, f'{100*t["slope"]:+.2g}$\\pm${100*t["err"]:.1g}', transform=a.transAxes,
                       fontsize=5.5, ha='right', va='bottom', color='0.25')
            if j == 0:
                a.set_ylabel(f'{lab} bin {b + 1}\n$\\Delta C_\\ell/C_\\ell$ [%]', fontsize=7)
            if i == len(combos) - 1:
                a.set_xlabel(pl)
    h = [Line2D([], [], color=c, marker=mk, ls='', mfc=c if conv == 'CLASS' else 'white', label=gl)
         for gl, (c, mk, conv) in seen.items()]
    h += [Line2D([], [], color='0.35', lw=0.8, label=r'fiducial mean $\pm$ single-run scatter'),
          Line2D([], [], color='k', ls=':', lw=0.8, label=r'$\Lambda$CDM derivative-box mean')]
    fig.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=6.5)
    fig.suptitle(f'{sample}: residual averaged over {blab} (one realisation per point; slope per unit parameter in %)',
                 fontsize=7, y=0.995)
    files = F._save(fig, fname, sample, dict(rows=[]))
    plt.close(fig)
    res, _ = F._paths()
    (res.parent/f'cosmo_trends_{sample}.json').write_text(json.dumps(dict(trends=T, excluded=out['excluded'], runs=[
        {k: e[k] for k in ('name', 'site', 'group', 'pars', 'out_of_domain')} for e in out['runs']]), indent=1))
    return files


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='_v2')
    ap.add_argument('--samples', nargs='+', default=['DESY6', 'NGC'])
    ap.add_argument('--provisional', action='store_true')
    a = ap.parse_args()
    F.OPT.update(tag=a.tag, provisional=a.provisional)
    for s in a.samples:
        print(fig_cosmo_spectra(s))
        print(fig_cosmo_trends(s))
