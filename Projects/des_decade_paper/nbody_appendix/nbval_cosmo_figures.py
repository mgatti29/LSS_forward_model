#!/usr/bin/env python3
"""N-body accuracy appendix: cosmology dependence of the emulator residuals (pilot, 2026-12-30).

Inputs: nbval_compare results of
  base  (results_v2)  the 200-run Fiducial ensemble (variance proxy, reference) and the NERSC LCDM CLASS derivative
                      boxes (Omega_m / sigma_8 steps; production neutrino set-up 1 ncdm deg 3: the reference baseline)
  extra (results_hyp) the Hypatia production measurements (nbval_import_hypatia.py): LCDM / wCDM / w0waCDM, TF / CLASS
Each run is compared with its own-cosmology, own-shell-layout, own-n(z) theory + Poisson particle noise:
R = C_sim / (C_th + N) - 1 on 12 broad log bins, for every tomographic pair (auto and cross).  A run enters a backend
only inside that emulator's validated domain (nbval_compare writes no theory otherwise).
Error per point = single-realisation scatter of the same quantity over the 200 Fiducial runs.

Figures (figdir): nbody_cosmo_validation_<s> (paper: residual spectra + trends), nbody_cosmo_cross_<s> (cross
spectra), nbody_cosmo_spectra_<s> / nbody_cosmo_trends_<s> (internal: all groups incl. derivative boxes).
Numbers: <workdir>/cosmo_trends_<s>.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nbval_figures as F                         # noqa: E402

BACKENDS = (('ee2:const', 'EE2'), ('goku-W:const', 'GokuEmu-W'))
BANDS = (('l300_700', (4, 5, 6), r'$300<\ell<750$'), ('l750_2048', (7, 8, 9, 10, 11), r'$750<\ell<2048$'))
PARS = (('Omega_m', r'$\Omega_{\rm m}$'), ('sigma8', r'$\sigma_8$'), ('w0', r'$w_0$'), ('wa', r'$w_a$'),
        ('m_nu', r'$\Sigma m_\nu$ [eV]'))
GROUP_STYLE = {('LCDM', 'CLASS'): ('#7570b3', 's', r'$\Lambda$CDM CLASS (NERSC derivative boxes)'),
               ('LCDM', 'TF'): ('#1f78b4', 'D', r'$\Lambda$CDM TF'),
               ('wCDM', 'CLASS'): ('#1b9e77', 'o', 'wCDM CLASS'), ('wCDM', 'TF'): ('#66a61e', 'D', 'wCDM TF'),
               ('w0waCDM', 'CLASS'): ('#d95f02', 'o', r'$w_0w_a$CDM CLASS'),
               ('w0waCDM', 'TF'): ('#e7298a', 'D', r'$w_0w_a$CDM TF')}
EXCLUDE = ('fid_', 'fidsmall_', 'twin_', 'fs2', 'flam_')
OPTS = dict(base='_v2', extra=('_hyp',))


def sigma8_of(c, cache):
    """Linear total-matter sigma_8 (CAMB, z=0) of a row cosmology; TF runs carry the simulation's dSigma8."""
    if 'sigma8_sim' in c:
        return float(c['sigma8_sim'])
    key = json.dumps({k: c[k] for k in ('h', 'Omega_b', 'Omega_cb', 'Omega_nu', 'As', 'n_s', 'w0', 'wa')}, sort_keys=True)
    key += json.dumps(c.get('nu'), sort_keys=True)
    if key not in cache:
        import camb
        import nbval_theory as T
        cache[key] = float(camb.get_results(T.camb_params(c, kmax=10.)).get_sigma8_0())
    return cache[key]


def incomplete(npz):
    """Steps listed as missing by the measurement (density_source.missing): an incomplete lightcone is excluded."""
    try:
        m = json.loads(str(np.load(npz, allow_pickle=False)['meta']))
    except Exception:
        return []
    return list(m.get('density_source', {}).get('missing', []) or [])


def band_mean(x, idx):
    return float(np.mean([x[i] for i in idx]))


def _load(tag):
    res = F._paths()[0].parent/('results' + tag)
    if not (res/'index.json').exists():
        return None, None, res
    return np.load(res/'bandpowers.npz'), json.loads((res/'index.json').read_text()), res


def resid_pair(d, row, a, b, backend, cal=False):
    """Broad-bin residual C/(T+N) of tomographic pair (a, b); per-run Poisson factors (sn_counts) on autos if cal."""
    pre = f'{row["name"]}|{row["sample"]}'
    k = pre + f'|th|{backend}'
    if k not in d.files:
        return None
    pairs = [tuple(p) for p in row['pairs']]
    i = pairs.index((min(a, b), max(a, b)))
    m, t, n = d[pre + '|meas'][i], d[k][i], d[pre + '|noise'][i]
    fac = F.NOISE_CAL.get((row['sample'], row['name'])) if (cal and a == b) else None
    if fac is not None:
        n = n*fac[a]
    return F.rebin(m)/(F.rebin(t) + F.rebin(n))


def pairs_of(nb=4):
    return [(a, b) for a in range(nb) for b in range(a, nb)]


def collect(sample):
    """Fiducial statistics (base), derivative boxes (base) and every extra (Hypatia) run, per backend x pair."""
    F.OPT['tag'] = OPTS['base']
    F.load_noise_cal(sample)
    d0, idx0, res0 = _load(OPTS['base'])
    cfile = res0/'sigma8_cache.json'
    cache = json.loads(cfile.read_text()) if cfile.exists() else {}
    workdir = res0.parent
    rows0 = [r for r in idx0['rows'] if r['sample'] == sample and r['kind'] == 'gower']
    fid = [r for r in rows0 if r['name'].startswith('fid_') and r['name'].endswith('_big')]
    out = dict(fid={}, runs=[], excluded=[], n_fid=len(fid))
    for be, _ in BACKENDS:
        for (a, b) in pairs_of():
            R = np.array([resid_pair(d0, r, a, b, be, True) for r in fid]) - 1
            bm = {k: np.array([band_mean(x, ix) for x in R]) for k, ix, _ in BANDS}
            out['fid'][f'{be}|{a}{b}'] = dict(mean=R.mean(0).tolist(), sd=R.std(0, ddof=1).tolist(),
                                              band={k: (float(v.mean()), float(v.std(ddof=1))) for k, v in bm.items()})
        # tomographic-average of the four autos (trend panels)
        R = np.array([np.mean([resid_pair(d0, r, a, a, be, True) for a in range(4)], 0) for r in fid]) - 1
        out['fid'][f'{be}|autoavg'] = dict(mean=R.mean(0).tolist(), sd=R.std(0, ddof=1).tolist(),
                                           band={k: (float(np.mean([band_mean(x, ix) for x in R])),
                                                     float(np.std([band_mean(x, ix) for x in R], ddof=1)))
                                                 for k, ix, _ in BANDS})
    sources = [(d0, [r for r in rows0 if r['name'].startswith('der_')])]
    for tag in OPTS['extra']:
        d1, idx1, _ = _load(tag)
        if d1 is not None:
            sources.append((d1, [r for r in idx1['rows'] if r['sample'] == sample and r['kind'] == 'gower'
                                 and not r['name'].startswith(EXCLUDE)]))
    for d, rows in sources:
        for r in rows:
            miss = incomplete(workdir/'out'/f"{r['name']}.npz")
            if miss:
                out['excluded'].append(dict(name=r['name'], missing=miss))
                continue
            c = r['cosmo']
            e = dict(name=r['name'], site=r.get('site', 'nersc'), group=list(F.family(r)),
                     pars=dict(Omega_m=c['Omega_m'], sigma8=sigma8_of(c, cache), w0=c.get('w0', -1.),
                               wa=c.get('wa', 0.), m_nu=c.get('m_nu', np.nan), h=c['h'], n_s=c['n_s'],
                               Omega_b=c['Omega_b'], As_rescale=c.get('As_rescale')),
                     resid={}, out_of_domain=sorted(r.get('errors', {})))
            for be, _ in BACKENDS:
                for (a, b) in pairs_of():
                    x = resid_pair(d, r, a, b, be)
                    if x is not None:
                        e['resid'][f'{be}|{a}{b}'] = (x - 1).tolist()
                if all(f'{be}|{a}{a}' in e['resid'] for a in range(4)):
                    e['resid'][f'{be}|autoavg'] = np.mean([e['resid'][f'{be}|{a}{a}'] for a in range(4)], 0).tolist()
            out['runs'].append(e)
    cfile.write_text(json.dumps(cache, indent=1))
    ell = F.ell_broad(d0['ell'])
    return ell, out


def is_deriv(e):
    return e['name'].startswith('der_')


def baseline(out, key, ix=None):
    """Mean (and error of the mean) of the LCDM CLASS derivative boxes, per broad bin or band-averaged with ix."""
    Y = [np.array(e['resid'][key]) for e in out['runs'] if is_deriv(e) and key in e['resid']]
    if len(Y) < 3:
        return None
    Y = np.array(Y) if ix is None else np.array([band_mean(y, ix) for y in Y])
    return Y.mean(0), Y.std(0, ddof=1)/np.sqrt(len(Y)), len(Y)


def _wfit(x, y, s):
    X = np.vstack([np.ones_like(x), x - x.mean()]).T
    cov = np.linalg.inv(X.T @ X)*s**2
    beta = cov @ X.T @ y/s**2
    return float(beta[1]), float(np.sqrt(cov[1, 1]))


def trends(out):
    """Per backend x pair (and the auto average) x band x subset (hypatia / hypatia-TF / hypatia-CLASS / all):
    mean residual, offset from the derivative-box baseline, chi2 of the runs about that baseline (sigma = Fiducial
    single-run scatter), single-parameter slopes, and a joint linear fit in (Omega_m, sigma8, w0, wa, m_nu, TF flag)
    when the subset has enough runs.  Pilot: read slopes as indicative."""
    T = {}
    keys = [f'{a}{b}' for a, b in pairs_of()] + ['autoavg']
    subsets = dict(hypatia=lambda e: not is_deriv(e), hyp_TF=lambda e: not is_deriv(e) and e['group'][1] == 'TF',
                   hyp_CLASS=lambda e: not is_deriv(e) and e['group'][1] == 'CLASS', all=lambda e: True)
    for be, _ in BACKENDS:
        for pk in keys:
            key = f'{be}|{pk}'
            fb = out['fid'][key]['band']
            for bk, ix, _ in BANDS:
                bl = baseline(out, key, ix)
                s = fb[bk][1]
                for sn, sel_f in subsets.items():
                    sel = [e for e in out['runs'] if sel_f(e) and key in e['resid']]
                    if len(sel) < 3:
                        continue
                    y = np.array([band_mean(e['resid'][key], ix) for e in sel])
                    ref = bl[0] if bl is not None else fb[bk][0]
                    ent = dict(n=len(sel), mean=float(y.mean()), sem=float(s/np.sqrt(len(sel))),
                               sd_runs=float(y.std(ddof=1)), sigma_run_fid=s, fid_mean=fb[bk][0],
                               deriv_baseline=None if bl is None else [float(bl[0]), float(bl[1]), bl[2]],
                               offset_from_baseline=float(y.mean() - ref),
                               chi2_about_baseline=float(np.sum(((y - ref)/s)**2)), dof=len(sel),
                               runs={e['name']: float(v) for e, v in zip(sel, y)})
                    for p, _ in PARS:
                        x = np.array([e['pars'][p] for e in sel], float)
                        if np.all(np.isfinite(x)) and np.ptp(x) > 1e-9:
                            sl, er = _wfit(x, y, s)
                            ent[p] = dict(slope=sl, err=er, z=sl/er, range=[float(x.min()), float(x.max())],
                                          delta_over_range=sl*float(np.ptp(x)))
                    if sn in ('hypatia', 'all') and len(sel) >= 10:
                        cols = [p for p, _ in PARS if np.ptp([e['pars'][p] for e in sel]) > 1e-9]
                        X = [np.array([e['pars'][p] for e in sel], float) for p in cols]
                        names = list(cols)
                        tf = np.array([e['group'][1] == 'TF' for e in sel], float)
                        if 0 < tf.sum() < len(tf):
                            X.append(tf); names.append('TF_flag')
                        X = np.vstack([np.ones(len(sel))] + [x - x.mean() for x in X]).T
                        if X.shape[0] > X.shape[1] + 2:
                            cov = np.linalg.pinv(X.T @ X)*s**2
                            beta = cov @ X.T @ y/s**2
                            chi2 = float(np.sum(((y - X @ beta)/s)**2))
                            ent['joint'] = {nm: dict(coef=float(beta[i + 1]), err=float(np.sqrt(cov[i + 1, i + 1])))
                                            for i, nm in enumerate(names)}
                            ent['joint_chi2'] = chi2
                            ent['joint_dof'] = int(len(sel) - X.shape[1])
                    T[f'{key}|{bk}|{sn}'] = ent
    return T


def _style(e):
    col, mk, gl = GROUP_STYLE.get(tuple(e['group']), ('0.5', 'x', '/'.join(e['group'])))
    return col, mk, gl


def _ax(a, xlog=True):
    a.axhspan(-1, 1, color='0.94', zorder=-2, lw=0)
    a.axhline(0, color='k', lw=0.4)
    if xlog:
        a.set_xscale('log')
        a.set_xlim(30, 2048)


def fig_cosmo_validation(sample='DESY6', fname='nbody_cosmo_validation', band='l750_2048'):
    """Paper figure.  Rows 1-2: EE2 / GokuEmu-W residual spectra (auto, bins 1-4) of every Hypatia cosmology, colour =
    model family, solid = CLASS, dashed = TF; grey band = Fiducial mean +- single-realisation scatter; dotted = mean of
    the LCDM CLASS derivative boxes.  Row 3: band-averaged residual (four autos, l 750-2048) against sigma8, Omega_m,
    w0 and sum m_nu; filled = EE2, open = GokuEmu-W; error bar = Fiducial single-realisation scatter."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    ell, out = collect(sample)
    hyp = [e for e in out['runs'] if not is_deriv(e)]
    ix = dict((k, i) for k, i, _ in BANDS)[band]
    blab = dict((k, l) for k, _, l in BANDS)[band]
    plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6})
    fig = plt.figure(figsize=(7.1, 5.9))
    gs = fig.add_gridspec(3, 4, hspace=0.12, wspace=0.08, height_ratios=(1, 1, 1.1))
    top = [[fig.add_subplot(gs[r, c]) for c in range(4)] for r in range(2)]
    for r in range(2):
        for c in range(4):
            top[r][c].sharex(top[0][0]); top[r][c].sharey(top[0][0])
    seen = {}
    for r_, (be, lab) in enumerate(BACKENDS):
        for b in range(4):
            a = top[r_][b]
            key = f'{be}|{b}{b}'
            f = out['fid'][key]
            m, s = 100*np.array(f['mean']), 100*np.array(f['sd'])
            a.fill_between(ell, m - s, m + s, color='0.82', lw=0, zorder=0)
            bl = baseline(out, key)
            if bl is not None:
                a.plot(ell, 100*bl[0], color='k', lw=0.9, ls=':', zorder=4)
            n = 0
            for e in hyp:
                if key not in e['resid']:
                    continue
                col, mk, gl = _style(e)
                ls = '-' if e['group'][1] == 'CLASS' else '--'
                a.plot(ell, 100*np.array(e['resid'][key]), color=col, lw=0.75, ls=ls, alpha=0.9, zorder=2)
                seen[gl] = (col, mk, ls)
                n += 1
            _ax(a)
            a.set_ylim(-6, 6)
            a.text(0.04, 0.95, f'{lab}  bin {b + 1}', transform=a.transAxes, fontsize=6.5, va='top')
            a.text(0.96, 0.05, f'n={n}/{len(hyp)}', transform=a.transAxes, fontsize=5.5, ha='right', color='0.3')
            if b == 0:
                a.set_ylabel(r'$C^{\rm sim}_\ell/(C^{\rm th}_\ell+N)-1$ [%]', fontsize=7)
            else:
                a.tick_params(labelleft=False)
            if r_ == 0:
                a.tick_params(labelbottom=False)
            else:
                a.set_xlabel(r'$\ell$', labelpad=1)
    tp = (('sigma8', r'$\sigma_8$'), ('Omega_m', r'$\Omega_{\rm m}$'), ('w0', r'$w_0$'), ('m_nu', r'$\Sigma m_\nu$ [eV]'))
    T = trends(out)
    for j, (p, pl) in enumerate(tp):
        a = fig.add_subplot(gs[2, j])
        for k_, (be, lab) in enumerate(BACKENDS):
            key = f'{be}|autoavg'
            s = out['fid'][key]['band'][band][1]
            bl = baseline(out, key, ix)
            if bl is not None:
                a.axhline(100*bl[0], color='k' if k_ == 0 else '0.55', lw=0.8, ls=':', zorder=1)
            for e in hyp:
                if key not in e['resid']:
                    continue
                col, mk, _ = _style(e)
                a.errorbar(e['pars'][p], 100*band_mean(e['resid'][key], ix), yerr=100*s, fmt=mk, ms=3.2, color=col,
                           mfc=col if k_ == 0 else 'white', mew=0.8, elinewidth=0.5, capsize=0, zorder=3)
            t = T.get(f'{key}|{band}|hypatia', {}).get(p)
            if t:
                a.text(0.03 + 0.5*k_, 0.04, f'{lab[:4]}: {100*t["slope"]:+.2g}$\\pm${100*t["err"]:.1g}',
                       transform=a.transAxes, fontsize=5.2, color='0.25')
        _ax(a, xlog=False)
        a.set_ylim(-4, 3)
        a.set_xlabel(pl, labelpad=1)
        if j == 0:
            a.set_ylabel(f'mean of autos, {blab} [%]', fontsize=7)
        else:
            a.tick_params(labelleft=False)
    h = [Line2D([], [], color=c, ls=ls, marker=mk, ms=3, lw=0.9, label=gl) for gl, (c, mk, ls) in seen.items()]
    h += [Line2D([], [], color='0.6', lw=5, alpha=0.5, label=r'Fiducial mean $\pm$ single-run scatter'),
          Line2D([], [], color='k', ls=':', lw=0.9, label=r'$\Lambda$CDM CLASS derivative-box mean'),
          Line2D([], [], color='0.3', marker='o', ls='', ms=3, label='EE2 (filled) / GokuEmu-W (open)')]
    fig.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, 0.035), ncol=3, frameon=False, fontsize=6.3)
    files = F._save(fig, fname, sample, dict(rows=[]))
    plt.close(fig)
    _write_json(sample, out, T)
    return files


def fig_cosmo_cross(sample='DESY6', fname='nbody_cosmo_cross'):
    """Internal: residual spectra of the six cross pairs (rows EE2 / GokuEmu-W), Hypatia runs by family over the
    Fiducial band; the matching mean of the two autos of each run is shown in the json (cross - auto mean)."""
    import matplotlib.pyplot as plt
    ell, out = collect(sample)
    hyp = [e for e in out['runs'] if not is_deriv(e)]
    xp = [(a, b) for a, b in pairs_of() if a != b]
    fig, ax = plt.subplots(2, len(xp), figsize=(7.1, 3.2), sharex=True, sharey=True,
                           gridspec_kw=dict(hspace=0.08, wspace=0.06))
    for r_, (be, lab) in enumerate(BACKENDS):
        for c_, (a_, b_) in enumerate(xp):
            a = ax[r_, c_]
            key = f'{be}|{a_}{b_}'
            f = out['fid'][key]
            m, s = 100*np.array(f['mean']), 100*np.array(f['sd'])
            a.fill_between(ell, m - s, m + s, color='0.82', lw=0)
            bl = baseline(out, key)
            if bl is not None:
                a.plot(ell, 100*bl[0], color='k', lw=0.8, ls=':')
            for e in hyp:
                if key in e['resid']:
                    col, _, _ = _style(e)
                    a.plot(ell, 100*np.array(e['resid'][key]), color=col, lw=0.6,
                           ls='-' if e['group'][1] == 'CLASS' else '--', alpha=0.85)
            _ax(a)
            a.set_ylim(-6, 6)
            a.text(0.05, 0.93, f'{lab[:4]} {a_ + 1}x{b_ + 1}', transform=a.transAxes, fontsize=6, va='top')
            if r_ == 1:
                a.set_xlabel(r'$\ell$')
        ax[r_, 0].set_ylabel('residual [%]')
    files = F._save(fig, fname, sample, dict(rows=[]))
    plt.close(fig)
    return files


def fig_cosmo_trends(sample='DESY6', fname='nbody_cosmo_trends', band='l750_2048'):
    """Internal: band residual of every non-fiducial run (incl. the derivative boxes) against all five parameters,
    rows EE2 / GokuEmu-W x bins 1 and 4."""
    import matplotlib.pyplot as plt
    ell, out = collect(sample)
    ix = dict((k, i) for k, i, _ in BANDS)[band]
    combos = [(be, lab, b) for be, lab in BACKENDS for b in (0, 3)]
    fig, ax = plt.subplots(len(combos), len(PARS), figsize=(7.1, 1.45*len(combos) + 0.6), sharey='row', sharex='col',
                           gridspec_kw=dict(hspace=0.1, wspace=0.08))
    for i, (be, lab, b) in enumerate(combos):
        key = f'{be}|{b}{b}'
        fm, fs = out['fid'][key]['band'][band]
        bl = baseline(out, key, ix)
        for j, (p, pl) in enumerate(PARS):
            a = ax[i, j]
            a.axhspan(100*(fm - fs), 100*(fm + fs), color='0.85', lw=0)
            if bl is not None:
                a.axhline(100*bl[0], color='k', lw=0.8, ls=':')
            a.axhline(0, color='k', lw=0.4)
            for e in out['runs']:
                if key in e['resid']:
                    col, mk, _ = _style(e)
                    a.errorbar(e['pars'][p], 100*band_mean(e['resid'][key], ix), yerr=100*fs, fmt=mk, ms=2.5,
                               color=col, mfc=col if e['group'][1] == 'CLASS' else 'white', mew=0.7,
                               elinewidth=0.4, alpha=0.85)
            if j == 0:
                a.set_ylabel(f'{lab} bin {b + 1} [%]', fontsize=7)
            if i == len(combos) - 1:
                a.set_xlabel(pl)
    files = F._save(fig, fname, sample, dict(rows=[]))
    plt.close(fig)
    return files


def _write_json(sample, out, T):
    workdir = F._paths()[0].parent
    (workdir/f'cosmo_trends_{sample}.json').write_text(json.dumps(dict(
        trends=T, excluded=out['excluded'], n_fid=out['n_fid'], bands={k: list(v) for k, v, _ in BANDS},
        runs=[{k: e[k] for k in ('name', 'site', 'group', 'pars', 'out_of_domain')} for e in out['runs']]), indent=1))


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='_v2')
    ap.add_argument('--extra', nargs='*', default=['_hyp'])
    ap.add_argument('--samples', nargs='+', default=['DESY6', 'NGC'])
    ap.add_argument('--provisional', action='store_true')
    a = ap.parse_args()
    OPTS.update(base=a.base, extra=tuple(a.extra))
    F.OPT.update(tag=a.base, provisional=a.provisional)
    for s in a.samples:
        for fn in (fig_cosmo_validation, fig_cosmo_cross, fig_cosmo_trends):
            print(fn(s))
