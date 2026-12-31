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
# HMcode-2020 (no domain limit) is collected as a third, emulator-independent theory for the TF/CLASS cross-check only
ALL_BACKENDS = BACKENDS + (('hm2020:const', 'HMcode-2020'),)
VARIANTS = {True: ('_hyprl', 'hyprl_'), 'growth': ('_hypgr', 'hypgr_')}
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


def collect(sample, relabel=False):
    """Fiducial statistics (base), derivative boxes (base) and every extra (Hypatia) run, per backend x pair.
    relabel=True: TF runs are taken from results_hyprl (theory at the HYPOTHESIS sigma8_cb = dSigma8, see
    nbval_import_hypatia.py --relabel cb) instead of results_hyp; CLASS runs and derivative boxes unchanged.
    relabel='growth': TF runs from results_hypgr (theory x expected all-cold growth ratio, nbval_tf_growth.py)."""
    vtag, vpre = VARIANTS.get(relabel, (None, None))
    F.OPT['tag'] = OPTS['base']
    F.load_noise_cal(sample)
    d0, idx0, res0 = _load(OPTS['base'])
    cfile = res0/'sigma8_cache.json'
    cache = json.loads(cfile.read_text()) if cfile.exists() else {}
    workdir = res0.parent
    rows0 = [r for r in idx0['rows'] if r['sample'] == sample and r['kind'] == 'gower']
    fid = [r for r in rows0 if r['name'].startswith('fid_') and r['name'].endswith('_big')]
    out = dict(fid={}, runs=[], excluded=[], n_fid=len(fid))
    for be, _ in ALL_BACKENDS:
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
    for tag in tuple(OPTS['extra']) + ((vtag,) if vtag else ()):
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
            for be, _ in ALL_BACKENDS:
                for (a, b) in pairs_of():
                    x = resid_pair(d, r, a, b, be)
                    if x is not None:
                        e['resid'][f'{be}|{a}{b}'] = (x - 1).tolist()
                if all(f'{be}|{a}{a}' in e['resid'] for a in range(4)):
                    e['resid'][f'{be}|autoavg'] = np.mean([e['resid'][f'{be}|{a}{a}'] for a in range(4)], 0).tolist()
            out['runs'].append(e)
    if vtag:
        rl = {e['name'][len(vpre):] for e in out['runs'] if e['name'].startswith(vpre)}
        out['runs'] = [e for e in out['runs'] if not (e['name'].startswith('hyp_') and e['name'][4:] in rl)]
        out['relabelled'] = sorted(rl)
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


def _key_run(e):
    return e['name'].split('_', 1)[1] if e['name'].startswith(('hyp_', 'hyprl_', 'hypgr_')) else e['name']


def tf_nu_split(name, cache):
    """TF run: 2 ln(sigma8_3deg / sigma8_TF) at the theory A_s (GokuEmu-W sees only Sigma m_nu: 3 degenerate species
    assumed) and ln(A_s ratio) of the relabelled theory (hyprl / hyp).  Cached in results_v2/sigma8_cache.json."""
    workdir = F._paths()[0].parent
    k = 'nusplit|' + name
    if k not in cache:
        import camb
        import nbval_theory as T
        tc = json.loads(str(np.load(workdir/'out'/f'hyp_{name}.npz')['meta']))['theory_cosmo']
        trl = json.loads(str(np.load(workdir/'out'/f'hyprl_{name}.npz')['meta']))['theory_cosmo']
        s1 = camb.get_results(T.camb_params(tc, kmax=10.)).get_sigma8_0()
        s3 = camb.get_results(T.camb_params(dict(tc, nu=dict(masses=[tc['m_nu']/3]*3)), kmax=10.)).get_sigma8_0()
        cache[k] = dict(two_ln_3deg_over_TF=float(2*np.log(s3/s1)), ln_As_relabel=float(np.log(trl['As']/tc['As'])))
    return cache[k]


def relabel_diagnostics(before, after, band, resp=None, backends=BACKENDS):
    """Numbers behind fig_relabel (offsets from the derivative baseline, fractions):
      groups   per backend x state: TF / CLASS means (Hypatia runs inside that backend)
      common   TF runs inside both EE2 and GokuEmu-W: EE2 (exact TF linear: CAMB 1 massive + N_ur), GokuEmu-W, and
               GokuEmu-W with its TF neutrino-convention bias removed: residual raised by r * 2 ln(s8_3deg/s8_TF),
               r = d ln C_th / d ln A_s measured per run from the relabelling itself
      joint    GokuEmu-W joint fit (Omega_m, sigma8, w0, wa, m_nu, TF flag) over TF + CLASS, before / after, raw and
               with the convention fix.
    resp: {run: r} to use instead of the relabelling-derived response (e.g. for the growth-corrected 'after')."""
    ix = dict((k, i) for k, i, _ in BANDS)[band]
    res0 = F._paths()[0].parent/('results' + OPTS['base'])
    cfile = res0/'sigma8_cache.json'
    cache = json.loads(cfile.read_text()) if cfile.exists() else {}
    hb = {_key_run(e): e for e in before['runs'] if not is_deriv(e)}
    ha = {_key_run(e): e for e in after['runs'] if not is_deriv(e)}
    bl, sig = {}, {}
    for be, _ in backends:
        key = f'{be}|autoavg'
        b_ = baseline(before, key, ix)
        bl[be] = b_[0] if b_ is not None else 0.
        sig[be] = before['fid'][key]['band'][band][1]
    val = {}                         # (run, backend) -> dict(state -> offset)
    for k, e in hb.items():
        for be, _ in backends:
            key = f'{be}|autoavg'
            if key not in e['resid']:
                continue
            b = band_mean(e['resid'][key], ix)
            if e['group'][1] != 'TF':
                val[k, be] = dict(before=b - bl[be], after=b - bl[be], before_conv=b - bl[be], after_conv=b - bl[be])
                continue
            a = band_mean(ha[k]['resid'][key], ix)
            ns = tf_nu_split(k, cache)
            r = resp[k] if resp is not None else -(np.log1p(a) - np.log1p(b))/ns['ln_As_relabel']
            d = dict(before=b - bl[be], after=a - bl[be], resp=r)
            c = r*ns['two_ln_3deg_over_TF'] if be.startswith('goku') else 0.
            d['before_conv'] = (1 + b)*np.exp(c) - 1 - bl[be]
            d['after_conv'] = (1 + a)*np.exp(c) - 1 - bl[be]
            val[k, be] = d
    cfile.write_text(json.dumps(cache, indent=1))
    st4 = ('before', 'after', 'before_conv', 'after_conv')

    def stat(v):
        v = np.array(v)
        return dict(n=len(v), mean=float(v.mean()), sem=float(v.std(ddof=1)/np.sqrt(len(v))) if len(v) > 1 else None)
    D = dict(band=band, baseline=bl, groups={}, common={}, joint={})
    for be, _ in backends:
        for g in ('TF', 'CLASS'):
            ks = [k for k in hb if (k, be) in val and hb[k]['group'][1] == g]
            if ks:
                D['groups'][f'{be}|{g}'] = {st: stat([val[k, be][st] for k in ks]) for st in st4}
    com = [k for k in hb if hb[k]['group'][1] == 'TF' and all((k, be) in val for be, _ in BACKENDS)]
    D['common']['runs'] = com
    if len(com) > 1:
        for be, _ in backends:
            D['common'][be] = {st: stat([val[k, be][st] for k in com]) for st in st4}
            x = np.array([hb[k]['pars']['m_nu'] for k in com])
            for st in st4:
                y = np.array([val[k, be][st] for k in com])
                sl, er = _wfit(x, y, sig[be])
                D['common'][be][st]['m_nu_slope'] = [sl, er]
    be = BACKENDS[1][0]
    ks = [k for k in hb if (k, be) in val]
    if len(ks) >= 10:
        for st in st4:
            y = np.array([val[k, be][st] for k in ks])
            X = np.array([[hb[k]['pars']['Omega_m'],
                           (ha[k] if st.startswith('after') and k in ha else hb[k])['pars']['sigma8'],
                           hb[k]['pars']['w0'], hb[k]['pars']['wa'], hb[k]['pars']['m_nu'],
                           float(hb[k]['group'][1] == 'TF')] for k in ks])
            A = np.hstack([np.ones((len(y), 1)), X - X.mean(0)])
            cov = np.linalg.pinv(A.T @ A)*sig[be]**2
            beta = cov @ A.T @ y/sig[be]**2
            D['joint'][st] = dict(coef={n: [float(beta[i + 1]), float(np.sqrt(cov[i + 1, i + 1]))] for i, n in
                                        enumerate(('Omega_m', 'sigma8', 'w0', 'wa', 'm_nu', 'TF_flag'))},
                                  chi2=float(np.sum(((y - A @ beta)/sig[be])**2)), dof=int(len(y) - A.shape[1]),
                                  n=len(y))
    D['per_run'] = {f'{k}|{be}': v for (k, be), v in val.items()}
    return D


def fig_relabel(sample='DESY6', fname='nbody_cosmo_relabel', band='l750_2048'):
    """Internal diagnostic of the open TF-normalisation question (HYPOTHESIS, not an adopted relabelling): band
    residual (mean of the four autos) of every Hypatia run before (TF theory at total-matter sigma8 = dSigma8, as
    labelled) and after the hypothetical relabelling (TF theory at cold-matter sigma8_cb = dSigma8).  Rows
    GokuEmu-W / EE2; columns: against sum m_nu, against sigma8 (as labelled -> implied), and group summary (TF, CLASS
    means; TF-CLASS offset and the joint-fit TF flag and m_nu coefficient) before / after.  CLASS runs and the
    derivative baseline are identical in both states."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    ix = dict((k, i) for k, i, _ in BANDS)[band]
    blab = dict((k, l) for k, _, l in BANDS)[band]
    _, before = collect(sample)
    _, after = collect(sample, relabel=True)
    Tb, Ta = trends(before), trends(after)
    hb = {_key_run(e): e for e in before['runs'] if not is_deriv(e)}
    ha = {_key_run(e): e for e in after['runs'] if not is_deriv(e)}
    summ = {}
    plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6})
    D = relabel_diagnostics(before, after, band)
    fig, ax = plt.subplots(2, 4, figsize=(7.1, 4.4), gridspec_kw=dict(hspace=0.12, wspace=0.1,
                                                                        width_ratios=(1, 1, 0.7, 0.9)))
    for r_, (be, lab) in enumerate(BACKENDS[::-1]):
        key = f'{be}|autoavg'
        s = before['fid'][key]['band'][band][1]
        bl = baseline(before, key, ix)
        ref = bl[0] if bl is not None else 0.
        for c_, p in enumerate(('m_nu', 'sigma8')):
            a = ax[r_, c_]
            a.axhspan(100*(ref - s), 100*(ref + s), color='0.9', lw=0, zorder=0)
            a.axhline(100*ref, color='k', ls=':', lw=0.8, zorder=1)
            a.axhline(0, color='k', lw=0.4)
            for k, e in hb.items():
                if key not in e['resid']:
                    continue
                col, mk, _ = _style(e)
                y0 = 100*band_mean(e['resid'][key], ix)
                x0 = e['pars'][p]
                if e['group'][1] == 'TF' and k in ha and key in ha[k]['resid']:
                    y1 = 100*band_mean(ha[k]['resid'][key], ix)
                    x1 = ha[k]['pars'][p]
                    a.plot(x0, y0, mk, ms=3.4, mfc='white', mec=col, mew=0.7, alpha=0.7, zorder=2)
                    a.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='->', color=col, lw=0.5,
                                                                       alpha=0.7, shrinkA=1.5, shrinkB=1.5))
                    a.plot(x1, y1, mk, ms=3.6, color=col, zorder=3)
                else:
                    a.plot(x0, y0, mk, ms=3.6, color=col, zorder=3)
            for T_, st, al in ((Tb, 'before', 0.45), (Ta, 'after', 1.)):
                t = T_.get(f'{key}|{band}|hypatia', {}).get(p)
                if t:
                    a.text(0.03, 0.04 + 0.09*(st == 'after'), f'slope {st}: {100*t["slope"]:+.2g}$\\pm${100*t["err"]:.1g} %',
                           transform=a.transAxes, fontsize=5.6, color='k', alpha=al)
            a.set_ylim(-5, 2.5)
            if c_ == 0:
                a.set_ylabel(f'{lab}: mean of autos [%]', fontsize=7)
            else:
                a.tick_params(labelleft=False)
            if r_ == 1:
                a.set_xlabel(r'$\Sigma m_\nu$ [eV]' if p == 'm_nu' else r'$\sigma_8$ (labelled $\to$ implied)')
            else:
                a.tick_params(labelbottom=False)
        # group summary
        a = ax[r_, 2]
        a.axhspan(100*(ref - s), 100*(ref + s), color='0.9', lw=0, zorder=0)
        a.axhline(100*ref, color='k', ls=':', lw=0.8)
        a.axhline(0, color='k', lw=0.4)
        rows = []
        for st, T_ in (('before', Tb), ('after', Ta)):
            for sub, x, col in (('hyp_TF', 0, '#66a61e'), ('hyp_CLASS', 1, '#1b9e77')):
                t = T_.get(f'{key}|{band}|{sub}')
                if not t:
                    continue
                xx = x + (0.18 if st == 'after' else -0.18)
                a.errorbar(xx, 100*t['mean'], yerr=100*t['sd_runs']/np.sqrt(t['n']), fmt='D' if sub == 'hyp_TF' else 'o',
                           ms=4, color=col, mfc=col if st == 'after' else 'white', mew=0.8, capsize=1.5, elinewidth=0.7)
                rows.append((st, sub, t))
            j = T_.get(f'{key}|{band}|hypatia', {}).get('joint')
            summ[f'{be}|{st}'] = dict(
                groups={sub: dict(n=t['n'], mean=t['mean'], sem_runs=t['sd_runs']/np.sqrt(t['n']),
                                  offset_from_baseline=t['offset_from_baseline'], sd_runs=t['sd_runs'],
                                  chi2_about_baseline=t['chi2_about_baseline'], dof=t['dof'],
                                  m_nu=t.get('m_nu'), sigma8=t.get('sigma8'))
                        for sb, sub, t in rows if sb == st},
                hypatia_m_nu=T_.get(f'{key}|{band}|hypatia', {}).get('m_nu'),
                joint=j, joint_chi2=T_.get(f'{key}|{band}|hypatia', {}).get('joint_chi2'),
                joint_dof=T_.get(f'{key}|{band}|hypatia', {}).get('joint_dof'))
            if j and 'TF_flag' in j:
                a.text(0.03, 0.04 + 0.09*(st == 'after'),
                       f'TF flag {st}: {100*j["TF_flag"]["coef"]:+.2f}$\\pm${100*j["TF_flag"]["err"]:.2f}',
                       transform=a.transAxes, fontsize=5.6, alpha=0.45 if st == 'before' else 1.)
        a.set_xticks([0, 1]); a.set_xticklabels(['TF', 'CLASS']); a.set_xlim(-0.6, 1.6)
        a.set_ylim(-5, 2.5); a.tick_params(labelleft=False)
        if r_ == 0:
            a.tick_params(labelbottom=False)
    # column 4: TF runs inside both domains (offset from each backend's derivative baseline), and the GokuEmu-W
    # joint-fit TF flag; open = as labelled, filled = relabelling hypothesis; 'conv' = GokuEmu-W TF
    # neutrino-convention bias removed
    for r_, a in enumerate(ax[:, 3]):
        a.axhline(0, color='k', lw=0.4)
        if r_ == 0:
            C = D['common']
            items = [('EE2', C.get(BACKENDS[0][0]), ('before', 'after'), '#444444'),
                     ('Goku', C.get(BACKENDS[1][0]), ('before', 'after'), '#999999'),
                     ('Goku+c', C.get(BACKENDS[1][0]), ('before_conv', 'after_conv'), '#777777')]
            title = f'TF runs in both domains (n={len(C.get("runs", []))})'
        else:
            J = D['joint']
            items = [('Goku', {k: dict(mean=v['coef']['TF_flag'][0], sem=v['coef']['TF_flag'][1]) for k, v in J.items()},
                      ('before', 'after'), '#999999'),
                     ('Goku+c', {k: dict(mean=v['coef']['TF_flag'][0], sem=v['coef']['TF_flag'][1])
                                     for k, v in J.items()}, ('before_conv', 'after_conv'), '#777777')]
            title = 'GokuEmu-W joint fit: TF flag'
        for i, (lab_, d, (sb, sa), col) in enumerate(items):
            if not d or sb not in d:
                continue
            for st, dx, mf in ((sb, -0.15, 'white'), (sa, 0.15, col)):
                a.errorbar(i + dx, 100*d[st]['mean'], yerr=100*(d[st]['sem'] or 0), fmt='D', ms=4, color=col, mfc=mf,
                           mew=0.8, capsize=1.5, elinewidth=0.7)
        a.set_xticks(range(len(items))); a.set_xticklabels([t[0] for t in items], fontsize=6)
        a.set_xlim(-0.6, len(items) - 0.4); a.set_ylim(-3, 2)
        a.yaxis.tick_right(); a.tick_params(labelsize=6)
        a.yaxis.set_label_position('right')
        a.set_ylabel('offset from derivative baseline [%]', fontsize=6)
        a.text(0.04, 0.96, title, transform=a.transAxes, fontsize=5.6, va='top')
    h = [Line2D([], [], color='0.4', marker='D', ls='', ms=3.4, mfc='white', label='TF: labelled $\\sigma_8$ = total (as now)'),
         Line2D([], [], color='0.4', marker='D', ls='', ms=3.4, label=r'TF: hypothetical $\sigma_{8,\rm cb}$ = dSigma8'),
         Line2D([], [], color='0.4', marker='o', ls='', ms=3.4, label='CLASS (unchanged)'),
         Line2D([], [], color='k', ls=':', lw=0.8, label=r'$\Lambda$CDM CLASS derivative-box mean $\pm$ single-run scatter')]
    h += [Line2D([], [], color=c, marker=m, ls='', ms=3.4, label=g) for (mo, pr), (c, m, g) in GROUP_STYLE.items()
          if any(tuple(e['group']) == (mo, pr) for e in hb.values())]
    fig.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, 0.03), ncol=3, frameon=False, fontsize=6)
    fig.suptitle(f'{sample}: TF sigma8_cb relabelling hypothesis ({blab}); REJECTED by the Hypatia audit 2026-12-31, labels correct\nGoku+c = GokuEmu-W TF neutrino-convention bias removed', fontsize=7.5, y=1.0)
    files = F._save(fig, fname, sample, dict(rows=[]))
    plt.close(fig)
    workdir = F._paths()[0].parent
    per_run = {k: dict(group=e['group'], m_nu=e['pars']['m_nu'], sigma8_label=e['pars']['sigma8'],
                       sigma8_implied=ha.get(k, e)['pars']['sigma8'],
                       before={be: band_mean(e['resid'][f'{be}|autoavg'], ix) for be, _ in BACKENDS
                               if f'{be}|autoavg' in e['resid']},
                       after={be: band_mean(ha[k]['resid'][f'{be}|autoavg'], ix) for be, _ in BACKENDS
                              if k in ha and f'{be}|autoavg' in ha[k]['resid']}) for k, e in hb.items()}
    (workdir/f'cosmo_relabel_{sample}_{band}.json').write_text(json.dumps(dict(
        status='HYPOTHESIS TEST: TF runs evaluated as if normalised to sigma8_cb = dSigma8; labels NOT changed',
        band=band, relabelled=after.get('relabelled', []), summary=summ, runs=per_run, diagnostics=D), indent=1))
    return files


def tf_growth_pred(sample, band):
    """Predicted residual of each run if it were a TF run: rho_l - 1 (expected all-cold growth of the TF runs vs the
    massive-nu growth of the theory, at fixed sigma8_tot(z=0)), mean of the four autos, broad bins, band average
    (nbval_tf_growth.py, halofit and linear)."""
    ix = dict((k, i) for k, i, _ in BANDS)[band]
    S = json.loads((F._paths()[0].parent/'tf_growth'/'summary.json').read_text())
    out = {}
    for n, r in S.items():
        b = r['bands'].get(sample)
        if b is None:
            continue
        out[n] = dict(hf=band_mean(F.rebin(np.array(b['autoavg_hf_21'])), ix) - 1,
                      lin=band_mean(F.rebin(np.array(b['autoavg_lin_21'])), ix) - 1,
                      hfg=band_mean(F.rebin(np.array(b['autoavg_hfg_21'])), ix) - 1,
                      convention=r['convention'], f_nu=r['f_nu'], m_nu=r['m_nu'], growth=r['growth'])
    return out


def _matched_pairs(hb, val, be, nmax=1.0):
    """Nearest-neighbour CLASS -> TF pairs in standardised (Omega_m, sigma8, w0, wa) among runs inside backend be;
    distance in units of the sample standard deviation of each parameter; pairs with distance > nmax dropped."""
    ks = [k for k in hb if (k, be) in val]
    if len(ks) < 4:
        return []
    P = np.array([[hb[k]['pars'][p] for p in ('Omega_m', 'sigma8', 'w0', 'wa')] for k in ks])
    sd = P.std(0); sd[sd == 0] = 1
    Z = dict(zip(ks, P/sd))
    cl = [k for k in ks if hb[k]['group'][1] == 'CLASS']
    tf = [k for k in ks if hb[k]['group'][1] == 'TF']
    out = []
    for c in cl:
        d = {t: float(np.linalg.norm(Z[c] - Z[t])) for t in tf}
        t = min(d, key=d.get)
        out.append(dict(CLASS=c, TF=t, dist=d[t], keep=d[t] <= nmax))
    return out


def growth_diagnostics(sample, band):
    """TF / CLASS comparison before and after the expected-growth correction of the TF theory (labels unchanged)."""
    _, before = collect(sample)
    _, after = collect(sample, relabel='growth')
    _, rl = collect(sample, relabel=True)
    Drl = relabel_diagnostics(before, rl, band, backends=ALL_BACKENDS)
    resp = {}
    for kb, v in Drl['per_run'].items():
        k, be = kb.split('|')
        if 'resp' in v:
            resp.setdefault(k, []).append(v['resp'])
    resp = {k: float(np.mean(v)) for k, v in resp.items()}
    D = relabel_diagnostics(before, after, band, resp=resp, backends=ALL_BACKENDS)
    pred = tf_growth_pred(sample, band)
    D['pred'] = pred
    D['resp'] = resp
    D['tf_minus_class'] = {}
    for be, _ in ALL_BACKENDS:
        for st in ('before', 'after', 'before_conv', 'after_conv'):
            t, c = D['groups'].get(f'{be}|TF', {}).get(st), D['groups'].get(f'{be}|CLASS', {}).get(st)
            if t and c:
                D['tf_minus_class'][f'{be}|{st}'] = dict(mean=t['mean'] - c['mean'],
                                                         sem=float(np.hypot(t['sem'] or 0, c['sem'] or 0)),
                                                         n_TF=t['n'], n_CLASS=c['n'])
        ks = [k for k in pred if pred[k]['convention'] == 'TF' and f'{k}|{be}' in D['per_run']]
        if ks:
            D['tf_minus_class'][f'{be}|predicted'] = dict(mean=float(np.mean([pred[k]['hf'] for k in ks])), sem=0.,
                                                          n_TF=len(ks))
            for v_ in ('hfg', 'lin'):
                D['tf_minus_class'][f'{be}|predicted_{v_}'] = dict(mean=float(np.mean([pred[k][v_] for k in ks])),
                                                                    sem=0., n_TF=len(ks))
    hb = {_key_run(e): e for e in before['runs'] if not is_deriv(e)}
    val = {tuple(k.split('|')): v for k, v in D['per_run'].items()}
    D['matched'] = {}
    for be, _ in ALL_BACKENDS:
        prs = _matched_pairs(hb, val, be)
        for pr in prs:
            for st in ('before', 'after', 'before_conv', 'after_conv'):
                pr[st] = val[pr['TF'], be][st] - val[pr['CLASS'], be][st]
            pr['pred'] = pred[pr['TF']]['hf'] - 0.
            pr['dpars'] = {p: hb[pr['TF']]['pars'][p] - hb[pr['CLASS']]['pars'][p]
                           for p in ('Omega_m', 'sigma8', 'w0', 'wa', 'm_nu')}
        D['matched'][be] = prs
    return before, after, D


def fig_growth(sample='DESY6', fname='nbody_cosmo_tfgrowth', band='l750_2048'):
    """TF vs CLASS after the Hypatia audit (2026-12-31: labels and IC normalisation correct).  Expected residual of the
    TF runs from their all-cold growth history (nbval_tf_growth.py) against the measured one.  Rows GokuEmu-W / EE2;
    columns: residual vs sum m_nu (open = theory as before, filled = TF theory x expected growth ratio), measured TF
    residual vs predicted, and TF - CLASS offsets (EE2, GokuEmu-W, GokuEmu-W with its TF neutrino-convention bias
    removed, HMcode-2020) before / after with the predicted mean.  Labels and mocks unchanged."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    ix = dict((k, i) for k, i, _ in BANDS)[band]
    blab = dict((k, l) for k, _, l in BANDS)[band]
    before, after, D = growth_diagnostics(sample, band)
    hb = {_key_run(e): e for e in before['runs'] if not is_deriv(e)}
    ha = {_key_run(e): e for e in after['runs'] if not is_deriv(e)}
    pred = D['pred']
    plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6})
    fig, ax = plt.subplots(2, 3, figsize=(7.1, 4.4), gridspec_kw=dict(hspace=0.12, wspace=0.12,
                                                                        width_ratios=(1, 1, 0.95)))
    for r_, (be, lab) in enumerate(BACKENDS[::-1]):
        key = f'{be}|autoavg'
        s = before['fid'][key]['band'][band][1]
        ref = D['baseline'][be]
        a = ax[r_, 0]
        a.axhspan(-100*s, 100*s, color='0.9', lw=0, zorder=0)
        a.axhline(0, color='k', ls=':', lw=0.8)
        for k, e in hb.items():
            if key not in e['resid']:
                continue
            col, mk, _ = _style(e)
            y0 = 100*(band_mean(e['resid'][key], ix) - ref)
            x0 = e['pars']['m_nu']
            if e['group'][1] == 'TF' and k in ha:
                y1 = 100*(band_mean(ha[k]['resid'][key], ix) - ref)
                a.plot(x0, y0, mk, ms=3.4, mfc='white', mec=col, mew=0.7, alpha=0.7)
                a.plot(x0, y1, mk, ms=3.6, color=col)
                a.plot([x0, x0], [y0, y1], color=col, lw=0.5, alpha=0.6)
            else:
                a.plot(x0, y0, mk, ms=3.6, color=col)
        a.set_ylim(-4, 2.5)
        a.set_ylabel(f'{lab}: offset from baseline [%]', fontsize=7)
        if r_ == 1:
            a.set_xlabel(r'$\Sigma m_\nu$ [eV]')
        else:
            a.tick_params(labelbottom=False)
        # measured vs predicted (TF runs, offset from the LCDM CLASS derivative baseline; dotted: mean of the Hypatia
        # CLASS runs inside this backend, if any)
        a = ax[r_, 1]
        cm = D['groups'].get(f'{be}|CLASS', {}).get('before', {}).get('mean')
        xs, ys = [], []
        for k, e in hb.items():
            if f'{k}|{be}' not in D['per_run'] or e['group'][1] != 'TF':
                continue
            col, mk, _ = _style(e)
            y = 100*D['per_run'][f'{k}|{be}']['before']
            x = 100*pred[k]['hf']
            a.plot(x, y, mk, ms=3.6, color=col)
            xs.append(x); ys.append(y)
        a.axhspan(-100*s, 100*s, color='0.9', lw=0, zorder=0)
        xx = np.array([-1.6, 0.1])
        a.plot(xx, xx, 'k-', lw=0.7)
        a.axhline(0, color='k', ls=':', lw=0.8)
        if cm is not None:
            a.axhline(100*cm, color='#1b9e77', ls='--', lw=0.7)
        if ys:
            a.text(0.03, 0.04, f'TF mean: measured {np.mean(ys):+.2f}%, predicted {np.mean(xs):+.2f}%',
                   transform=a.transAxes, fontsize=5.8)
        a.set_xlim(-1.5, 0.1); a.set_ylim(-4, 2.5); a.tick_params(labelleft=False)
        if r_ == 1:
            a.set_xlabel('predicted TF/CLASS effect [%]')
        else:
            a.tick_params(labelbottom=False)
            a.set_title('TF runs: measured (vs CLASS baseline) vs expected; line: equality', fontsize=6.3)
    # column 3: TF - CLASS offsets
    T = D['tf_minus_class']
    for r_, a in enumerate(ax[:, 2]):
        a.axhline(0, color='k', lw=0.4)
        if r_ == 0:
            items = [('EE2', 'ee2:const', ('before', 'after')), ('Goku', 'goku-W:const', ('before', 'after')),
                     ('Goku+c', 'goku-W:const', ('before_conv', 'after_conv')),
                     ('HMcode', 'hm2020:const', ('before', 'after'))]
            for i, (l_, be, (sb, sa)) in enumerate(items):
                for st, dx, mf in ((sb, -0.18, 'white'), (sa, 0.18, 'k')):
                    v = T.get(f'{be}|{st}')
                    if v:
                        a.errorbar(i + dx, 100*v['mean'], yerr=100*v['sem'], fmt='D', ms=4, color='k', mfc=mf,
                                   mew=0.8, capsize=1.5, elinewidth=0.7)
                pv = T.get(f'{be}|predicted')
                if pv:
                    a.plot(i, 100*pv['mean'], '*', color='#d95f02', ms=6)
                pg = T.get(f'{be}|predicted_hfg')
                if pg:
                    a.plot(i, 100*pg['mean'], 'x', color='#d95f02', ms=3.5, mew=0.8)
            a.set_xticks(range(len(items))); a.set_xticklabels([t[0] for t in items], fontsize=6)
            a.text(0.04, 0.96, 'TF $-$ CLASS mean offset', transform=a.transAxes, fontsize=6, va='top')
            a.tick_params(labelbottom=True)
        else:
            J = D['joint']
            for i, (l_, (sb, sa)) in enumerate((('Goku', ('before', 'after')), ('Goku+c', ('before_conv', 'after_conv')))):
                for st, dx, mf in ((sb, -0.18, 'white'), (sa, 0.18, 'k')):
                    if st in J:
                        c_ = J[st]['coef']['TF_flag']
                        a.errorbar(i + dx, 100*c_[0], yerr=100*c_[1], fmt='D', ms=4, color='k', mfc=mf, mew=0.8,
                                   capsize=1.5, elinewidth=0.7)
            a.set_xticks([0, 1]); a.set_xticklabels(['Goku', 'Goku+c'], fontsize=6)
            a.text(0.04, 0.96, 'GokuEmu-W joint fit: TF flag', transform=a.transAxes, fontsize=6, va='top')
        a.set_xlim(-0.6, (3.4 if r_ == 0 else 1.4)); a.set_ylim(-3, 1.5)
        a.yaxis.tick_right(); a.yaxis.set_label_position('right'); a.tick_params(labelsize=6)
        a.set_ylabel('[%]', fontsize=6)
    h = [Line2D([], [], color='0.4', marker='D', ls='', ms=3.4, mfc='white', label='TF, theory as before'),
         Line2D([], [], color='0.4', marker='D', ls='', ms=3.4, label='TF, theory x expected TF/CLASS ratio'),
         Line2D([], [], color='#d95f02', marker='*', ls='', ms=5, label=r'predicted (growth + cold-$\nu$ clustering)'),
         Line2D([], [], color='#d95f02', marker='x', ls='', ms=4, label='predicted (growth history only)'),
         Line2D([], [], color='k', ls=':', lw=0.8, label=r'$\Lambda$CDM CLASS derivative baseline $\pm$ single-run scatter'),
         Line2D([], [], color='#1b9e77', ls='--', lw=0.7, label='mean of the Hypatia CLASS runs')]
    h += [Line2D([], [], color=c, marker=m, ls='', ms=3.4, label=g) for (mo, pr), (c, m, g) in GROUP_STYLE.items()
          if any(tuple(e['group']) == (mo, pr) for e in hb.values())]
    fig.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, 0.03), ncol=3, frameon=False, fontsize=6)
    fig.suptitle(f'{sample}: TF vs CLASS neutrino treatment ({blab}); expected effect (growth history + cold-$\\nu$ nonlinear clustering) vs measured\n'
                 'labels and IC normalisation verified (Hypatia audit 2026-12-31); Goku+c = GokuEmu-W TF convention bias removed',
                 fontsize=7.5, y=1.0)
    files = F._save(fig, fname, sample, dict(rows=[]))
    plt.close(fig)
    workdir = F._paths()[0].parent
    (workdir/f'cosmo_tfgrowth_{sample}_{band}.json').write_text(json.dumps(dict(
        status='TF theory multiplied by the expected TF/CLASS ratio (all-cold growth + cold-nu nonlinear clustering, nbval_tf_growth.py); labels unchanged',
        band=band, diagnostics=D), indent=1, default=float))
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
    ap.add_argument('--relabel', action='store_true', help='also the TF sigma8_cb hypothesis diagnostic (results_hyprl)')
    ap.add_argument('--growth', action='store_true', help='also the TF growth-history diagnostic (results_hypgr)')
    a = ap.parse_args()
    OPTS.update(base=a.base, extra=tuple(a.extra))
    F.OPT.update(tag=a.base, provisional=a.provisional)
    for s in a.samples:
        for fn in (fig_cosmo_validation, fig_cosmo_cross, fig_cosmo_trends):
            print(fn(s))
        if a.relabel:
            for band in ('l750_2048', 'l300_700'):
                print(fig_relabel(s, fname='nbody_cosmo_relabel' + ('' if band == 'l750_2048' else '_' + band),
                                  band=band))
        if a.growth:
            for band in ('l750_2048', 'l300_700'):
                print(fig_growth(s, fname='nbody_cosmo_tfgrowth' + ('' if band == 'l750_2048' else '_' + band),
                                 band=band))
