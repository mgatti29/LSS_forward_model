"""Source-clustering (SC) validation appendix figures of the DES Y6 + DECADE SBI paper (called from paper_figures.ipynb).

fig_sc_mtng(case)       MTNG hydro truth vs the SC model (noisy + noiseless statistics), the existing appendix figure
                        (Projects/IA_non_gaussian/cheap_model_validation/Appendix_DES_IA_SC.ipynb, cell 29) re-rendered
                        unchanged from the same measurements (mtng_des1024_eval.py products, /pscratch/.../mtng/des1024_*).
mtng_summary(case)      numbers behind it: chi2_30 per model, rms and max |Delta/sigma| per statistic family.
fig_sc_replacement()    observed-SC removal + simulated-SC replacement (lpor_v2): in-model end-to-end synthetic recovery
                        (truth known) and the real-data noise-only residual of the final prescription, as S8 shifts.
Inputs are read only; nothing is recomputed.
"""
import json
import sys
from pathlib import Path

import numpy as np

IA_NG = Path('/global/u2/m/mgatti/LSS_forward_model/Projects/IA_non_gaussian')
K2I = Path('/global/cfs/cdirs/m5099/des_decade_run_outputs/sc_noise_unified/v1/exp_plots/osr/k2impact')
FIGDIR = Path('/global/u2/m/mgatti/LSS_forward_model/Projects/des_decade_paper/figures')

# MTNG: model tags of mtng_des1024_eval.py
MTNG_CASES = [('previous: $b_t$, $1/D$ noise', 'old', '#a3a3a3', 'o'),
              ('$b_t(z)$, Poisson $E[1/N]$, variance+kurtosis normalisation', 'slope_pois', '#1f4fd8', 'o'),
              ('production lpor_v2 noise (variance only), clustering $b_t$', 'prodv04_c1', '#ff9f1c', 's'),
              ('production lpor_v2 noise, $b_t$ refitted to noisy statistics', 'prodv04_c1_fit', '#d62728', 'D'),
              ('no SC: production branch at $b_t=0$ (Test 3)', 'nosc', '#2ca02c', 'v')]
FLOOR = ('truth with independent noise seeds (noise floor)', 'truth_shift500', '#000000', '.')
NOISELESS_FAMS = ('K2', 'KKK', 'K4', 'WPH_KK')


def mtng_cases(case):
    """MTNG_CASES restricted to the model tags that exist for this case (the production refit lands later)."""
    ev, _ = _ev()
    d = ev.paths(case)['evals']
    return [c for c in MTNG_CASES + [FLOOR] if (d/c[1]/'patch1'/'noisy').exists()]
TITLES = {'OBS2': r'$\langle\kappa_{\rm noisy}^2\rangle$', 'OBS3': r'$\langle\kappa_{\rm noisy}^3\rangle$',
          'OBS4': r'$\langle\kappa_{\rm noisy}^4\rangle$', 'KNN': r'$\langle\kappa_{\rm noisy}NN\rangle$',
          'WPH_OO': r'WPH $\kappa_{\rm noisy}\kappa_{\rm noisy}$', 'WPH_ON': r'WPH $\kappa_{\rm noisy}N$',
          'WPH_NO': r'WPH $N\kappa_{\rm noisy}$', 'K2': r'$\langle\kappa^2\rangle$', 'KKK': r'$\langle\kappa^3\rangle$',
          'K4': r'$\langle\kappa^4\rangle$', 'WPH_KK': r'WPH $\kappa\kappa$'}
LAYOUT = [['OBS2', 'OBS3', 'OBS4', 'KNN'], ['WPH_OO', 'WPH_ON', 'WPH_NO', None], ['K2', 'KKK', 'K4', 'WPH_KK']]
SURVEY = {'DES': r'MTNG, DES-like ($\lambda=24$)', 'DECADE': r'MTNG, DECADE-like ($\lambda=13$)'}


def _ev():
    sys.path.insert(0, str(IA_NG))
    import mtng_des1024_eval as ev
    import plot_des1024_statistics as sp
    return ev, sp


def _mtng_load(case):
    ev, sp = _ev()
    p = ev.paths(case)
    truth = ev.vector(case, 'truth_noisy', False)
    fam = truth[0]['families']
    sel = ev.selected_scales(fam, p['evals']/'truth_noisy'/'patch0'/'noisy'/'wph'/'truth'/'KK_-1_00.npz')
    tm = np.mean([h['draw_values'].mean(0) for h in truth], axis=0)
    grey = np.sqrt(np.mean([sp.variance(h['loo']) for h in truth], axis=0))
    out = {}
    for label, tag, color, marker in mtng_cases(case):
        vec = ev.vector(case, tag, False)
        vm = np.mean([h['draw_values'].mean(0) for h in vec], axis=0)
        err = np.sqrt(sum(sp.variance(v['loo'] - t['loo'], True) for v, t in zip(vec, truth))/4)
        out[tag] = ((vm - tm)/grey, err/grey)
    return fam, sel, out


def mtng_summary(case):
    """chi2_30 (noisy / noiseless, paired, single-survey units) and per-family rms / max |Delta/sigma| per model."""
    ev, _ = _ev()
    fam, sel, res = _mtng_load(case)
    s = {}
    for _, tag, _, _ in [c for c in mtng_cases(case) if c[1] != FLOOR[1]]:
        r, _e = res[tag]
        s[tag] = {f: dict(rms=float(np.sqrt(np.mean(r[(fam == f) & sel]**2))),
                          maxabs=float(np.max(np.abs(r[(fam == f) & sel]))))
                  for f in sum(LAYOUT, []) if f}
        s[tag]['chi2_noisy'] = float(ev.chi2_of(case, tag, False))
        try:
            st = {'old': 'old_signal', 'slope_pois': 'slope_signal', 'prodv04_c1': 'slope_signal'}.get(tag, tag + '_signal')
            s[tag]['chi2_noiseless'] = float(ev.chi2_of(case, st, True))
        except Exception as exc:                            # noiseless chi2 is stored for a subset of tags only
            s[tag]['chi2_noiseless'] = None
            s[tag]['chi2_noiseless_note'] = str(exc)[:120]
    return s


def fig_sc_mtng(case='DES', npoints=None, save=True):
    """All data-vector elements are plotted (npoints=None); no shaded band (2026-12-30 audit). Points: mean over the two
    patches and four draws of (model - truth), paired noise, in units of the one-patch, one-noise-draw truth jackknife
    sigma (the same unit as fig_sc_mtng_prod; not the chi2 unit); error bars: jackknife scatter of the paired
    difference (two-patch mean)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fam, sel, res = _mtng_load(case)
    YL = 1.0
    fig, axs = plt.subplots(3, 4, figsize=(7.2, 4.7), sharey=True)
    cases = mtng_cases(case)
    for k, (label, tag, color, marker) in enumerate(cases):
        r, e = res[tag]
        for row, fams in enumerate(LAYOUT):
            for col, f in enumerate(fams):
                if f is None or (tag == FLOOR[1] and f in NOISELESS_FAMS):
                    continue
                m = np.flatnonzero((fam == f) & sel)
                stride = 1 if npoints is None else max(1, int(np.ceil(len(m)/npoints)))
                idx = np.arange(0, len(m), stride)
                x = idx + stride*0.18*(k - (len(cases) - 1)/2)
                y = r[m][idx]
                yc = np.clip(y, -0.97*YL, 0.97*YL)
                out = np.abs(y) > YL                         # beyond the axis: open triangles at the edge
                if tag == FLOOR[1]:
                    axs[row, col].plot(x, yc, '.', ms=1.0, color='0.75', zorder=1, mec='none')
                    continue
                axs[row, col].errorbar(x[~out], y[~out], yerr=e[m][idx][~out], fmt=marker, ms=1.2, color=color,
                                       mec='none', elinewidth=.3, capsize=0, zorder=3 + k, alpha=.85)
                if out.any():
                    axs[row, col].plot(x[out & (y > 0)], yc[out & (y > 0)], ls="none", marker=6, ms=3, mfc='none', mec=color, mew=.5,
                                       zorder=10)
                    axs[row, col].plot(x[out & (y < 0)], yc[out & (y < 0)], ls='none', marker=7, ms=3, mfc='none',
                                       mec=color, mew=.5, zorder=10)
    for row, fams in enumerate(LAYOUT):
        for col, f in enumerate(fams):
            ax = axs[row, col]
            if f is None:
                ax.axis('off')
                continue
            ax.axhline(0, color='0.5', lw=.5)
            ax.set_title(TITLES[f], fontsize=8, pad=2)
            ax.set_ylim(-YL, YL)
            ax.set_yticks((-0.5, 0, 0.5))
            ax.tick_params(length=2, pad=1.5, labelsize=6.5)
            ax.xaxis.set_major_locator(plt.MaxNLocator(3, integer=True))
        axs[row, 0].set_ylabel(r'$\Delta/\sigma_1$', fontsize=8, labelpad=1)
    axs[0, 0].text(-0.02, 1.25, 'noisy', transform=axs[0, 0].transAxes, fontsize=8, weight='bold')
    axs[2, 0].text(-0.02, 1.2, 'noiseless', transform=axs[2, 0].transAxes, fontsize=8, weight='bold')
    for ax in axs[-1]:
        ax.set_xlabel('data-vector element', fontsize=7, labelpad=1)
    h = [Line2D([], [], color=c if t != FLOOR[1] else '0.75', marker=mk, ls='none', ms=4, label=lb)
         for lb, t, c, mk in cases]
    axs[1, 3].legend(handles=h, loc='center left', frameon=False, fontsize=7, handletextpad=.3,
                     title=SURVEY[case] + '\n' + r'$\sigma_1$: one patch, one noise draw', title_fontsize=7.5,
                     borderaxespad=0)
    fig.tight_layout(h_pad=.3, w_pad=.25)
    if save:
        for ext in ('png', 'pdf'):
            fig.savefig(FIGDIR/f'sc_mtng_statistics_{case}.{ext}', dpi=200, bbox_inches='tight')
    return fig


# ------------------------------------------------------------------------------------------------------------------
# MTNG with the production summary statistics (prod_stats_mtng.py, dst_mtng.py)
# ------------------------------------------------------------------------------------------------------------------
PROD_FAMS = ['CUM', 'PDF', 'PK', 'MN', 'MF', 'MFc', 'DST']
PROD_TITLES = {'CUM': 'cumulants $k_2$-$k_4$', 'PDF': 'PDF', 'PK': 'peaks', 'MN': 'minima', 'MF': '$V_0,V_1,V_2$',
               'MFc': '$V_0,V_1,V_2$ (edge-corrected)', 'DST': 'directional ST'}
MTNG_PROD = IA_NG.parent/'des_decade_paper'/'sc_appendix'/'mtng_prod'


def _prod_load(case, kind):
    """{tag: (residual/sigma, paired error/sigma)} per element; sigma = one-patch, one-noise-draw truth jackknife
    sigma (same unit as fig_sc_mtng; NOT the unit of the chi2_30 tables, which use the jackknife covariance of the
    two-patch, four-draw mean).  Paired error = jackknife scatter of the two-patch, draw-averaged paired difference.
    kind 'noisy' / 'signal' (noiseless)."""
    ev, _ = _ev()
    E = ev.paths(case)['evals']

    def load(tag):
        out = []
        for p in range(2):
            d = E/tag/f'patch{p}'/kind
            z = np.load(d/'prodstats.npz')
            v, l, lab = z['values'], z['loo'], list(z['labels'])
            if (d/'dst.npz').exists():
                y = np.load(d/'dst.npz')
                v = np.concatenate([v, y['values']], 1)
                ly = y['loo'] if 'loo' in y else np.full(y['values'].shape + (l.shape[-1],), np.nan)
                l = np.concatenate([l, ly], 1)
                lab += list(y['labels'])
            out.append((v, l, np.array(lab)))
        return out
    tr = load('truth_noisy')
    lab = tr[0][2]
    fam = np.array([x.split('|')[0] for x in lab])
    tm = np.mean([h[0].mean(0) for h in tr], 0)

    def jk(loo):
        d = loo - loo.mean(-1, keepdims=True)
        n = d.shape[-1]
        return d*np.sqrt((n - 1)/n)/2
    # one-patch, one-noise-draw jackknife sigma (the convention of fig_sc_mtng / plot_des1024_statistics.variance):
    # per patch and draw, (n-1)/n sum (loo - mean)^2, averaged over draws and the two patches
    def var1(loo):
        d = loo - loo.mean(-1, keepdims=True)
        n = loo.shape[-1]
        return (n - 1)/n*(d*d).sum(-1).mean(0)
    sig = np.sqrt(np.mean([var1(h[1]) for h in tr], 0))
    res = {}
    for _, tag, _, _ in MTNG_CASES + [FLOOR]:
        try:
            m = load(tag if kind == 'noisy' or tag != FLOOR[1] else tag)
        except FileNotFoundError:
            continue
        if m[0][2].size != lab.size:                       # e.g. dST not measured for this tag
            keep = np.isin(lab, m[0][2])
            vm = np.full(lab.size, np.nan)
            vm[keep] = np.mean([h[0].mean(0) for h in m], 0)
            e = np.full(lab.size, np.nan)
        else:
            vm = np.mean([h[0].mean(0) for h in m], 0)
            e = np.sqrt(sum((jk((a[1] - b[1]).mean(0))**2).sum(-1) for a, b in zip(m, tr)))
        res[tag] = ((vm - tm)/sig, e/sig)
    return fam, lab, res


def fig_sc_mtng_prod(case='DES', save=True):
    """MTNG truth vs the SC models in the production summary statistics (single tomographic bins, 7 production-like
    scales): every element of every family; top row noisy, bottom row noiseless (b only: prodv04_c1 = slope_pois).
    Points: two-patch, four-draw mean of (model - truth) in units of the one-patch, one-noise-draw truth jackknife
    sigma (as fig_sc_mtng), paired noise; error bars: jackknife scatter of the paired difference (none for dST: the
    models are measured on the full patch only, the jackknife is for the truth); light grey: truth with independent
    noise seeds (noise floor, noisy row only).  chi2 per family in prodstats_chi2_<case>.json and the companion table."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, axs = plt.subplots(2, len(PROD_FAMS), figsize=(10.5, 3.6), sharey='row')
    lim = (2.0, 3.0)
    for row, kind in enumerate(('noisy', 'signal')):
        fam, lab, res = _prod_load(case, kind)
        cases = [c for c in MTNG_CASES + [FLOOR] if c[1] in res]
        nout = [0]*len(PROD_FAMS)
        for col, f in enumerate(PROD_FAMS):
            ax = axs[row, col]
            m = np.flatnonzero(fam == f)
            for k, (label, tag, color, marker) in enumerate(cases):
                if kind == 'signal' and tag in (FLOOR[1], 'prodv04_c1'):
                    continue
                r, e = res[tag]
                x = np.arange(m.size) + 0.15*(k - 1.5)
                y = r[m]
                out = np.abs(y) > lim[row]                   # beyond the axis: drawn at the edge as open triangles
                nout[col] += int(out.sum()) if tag != FLOOR[1] else 0
                yc = np.clip(y, -lim[row]*0.97, lim[row]*0.97)
                if tag == FLOOR[1]:
                    ax.plot(x, yc, '.', ms=1.0, color='0.75', zorder=1, mec='none')
                    continue
                ax.errorbar(x[~out], y[~out], yerr=np.nan_to_num(e[m][~out]), fmt=marker, ms=1.0, color=color,
                            mec='none', elinewidth=.25, capsize=0, zorder=3 + k, alpha=.85)
                if out.any():
                    up, dn = out & (y > 0), out & (y < 0)
                    ax.plot(x[up], yc[up], ls='none', marker=6, ms=3, mfc='none', mec=color, mew=.5, zorder=10)
                    ax.plot(x[dn], yc[dn], ls='none', marker=7, ms=3, mfc='none', mec=color, mew=.5, zorder=10)
            ax.axhline(0, color='0.5', lw=.5)
            if row == 0:
                ax.set_title(PROD_TITLES[f], fontsize=7.5, pad=2)
            ax.tick_params(length=2, pad=1.5, labelsize=6)
            ax.xaxis.set_major_locator(plt.MaxNLocator(3, integer=True))
            ax.set_ylim(-lim[row], lim[row])
            if m.size == 0:
                ax.text(.5, .5, 'not measured', ha='center', transform=ax.transAxes, fontsize=6)
            if nout[col]:
                ax.text(.02, .03, f'{nout[col]} model points beyond $\\pm${lim[row]:g}', transform=ax.transAxes,
                        fontsize=5)
        axs[row, 0].set_ylabel(('noisy' if kind == 'noisy' else 'noiseless') + '\n' + r'$\Delta/\sigma_1$', fontsize=7.5)
    for ax in axs[-1]:
        ax.set_xlabel('data-vector element', fontsize=6.5, labelpad=1)
    h = [Line2D([], [], color=c if t != FLOOR[1] else '0.75', marker=mk, ls='none', ms=4, label=lb)
         for lb, t, c, mk in MTNG_CASES + [FLOOR]]
    fig.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=6.5, frameon=False,
               title=SURVEY[case] + r', production summary statistics; $\sigma$: one patch, one noise draw; '
               'dST without error bars (models measured on the full patch only)', title_fontsize=7)
    fig.tight_layout(h_pad=.3, w_pad=.25)
    if save:
        for ext in ('png', 'pdf'):
            fig.savefig(FIGDIR/f'sc_mtng_prodstats_{case}.{ext}', dpi=200, bbox_inches='tight')
    return fig


def mtng_chi2_table(case):
    """Companion table: chi2_30 per family (noisy, noiseless) for the MTNG and the production statistics."""
    rep = json.loads((MTNG_PROD/'mtng_prod_report.json').read_text())
    f = MTNG_PROD/f'prodstats_chi2_{case}_nosc.json'          # 2026-12-31 superset incl. the Test 3 no-SC tag
    prod = json.loads((f if f.exists() else MTNG_PROD/f'prodstats_chi2_{case}.json').read_text())
    x = MTNG_PROD/f'xbin_chi2_{case}_v2.json'                   # cross-bin combinations (Test 1)
    return dict(mtng=rep.get(case, rep), production=prod,
                production_xbin=json.loads(x.read_text()) if x.exists() else None)


# ------------------------------------------------------------------------------------------------------------------
# observed-SC removal + simulated-SC replacement
# ------------------------------------------------------------------------------------------------------------------
STATS = ['mom2', 'k2', 'mom3', 'k3', 'k4', 'pdf', 'peaks', 'minima', 'V0', 'V1', 'V2', 'V0c', 'all']
STAT_LAB = {'mom2': r'$\langle\kappa^2\rangle$', 'k2': r'$k_2$', 'mom3': r'$\langle\kappa^3\rangle$', 'k3': r'$k_3$',
            'k4': r'$k_4$', 'pdf': 'PDF', 'peaks': 'peaks', 'minima': 'minima', 'V0': '$V_0$', 'V1': '$V_1$',
            'V2': '$V_2$', 'V0c': r'$V_0^{\rm edge}$', 'nocum': 'no cumulants\n(network families)', 'all': 'all'}
E2E = {'DES Y6': 'e2e_DESY6_fam.json', 'BFD': 'e2e_BFD_fam.json',
       'DECADE NGC': 'e2e_NGCs4C03j_fd3.json', 'DECADE SGC': 'e2e_SGCs4C03j_fd3.json'}
REAL = {'DES Y6': 'DESY6', 'BFD': 'BFD', 'DECADE NGC': 'NGC', 'DECADE SGC': 'SGC'}
METHODS = [('HIST', 'historical (Poisson modulation on top of the observed SC)', '#8c8c8c', 's'),
           ('WS', 'selection-aware Wiener removal', '#ff9f1c', '^'),
           ('LPOr', 'production lpor_v2 (leave-own-pixel-out Wiener)', '#1f4fd8', 'o'),
           ('oracle', 'oracle (true observed SC removed)', 'k', 'x')]


def replacement_numbers():
    """Section B numbers with the 707-simulation template (sec_ab_707.json from sec_ab_707.py; the retired
    801-simulation template, test + fid included, is in sec_ab_retired801.json for reference only).
    in_model : Test 2 synthetic catalogues (truth known), 8 realisations, (mean, error of the mean) per statistic
    real_data: identical inputs, 14 realisations, (mean, single-realisation scatter, error of the mean); V0c = V0 with the
               edge-corrected estimator (projected with the V0 template).  Both S8 and Om, in sigma units."""
    ii = json.loads((Path(__file__).with_name('sec_ab_707.json')).read_text())
    out = {'template': ii.get('template', 'clean'), 'in_model': {}, 'real_data': {}}
    for samp, key in REAL.items():
        d = ii[key]['T2']
        out['in_model'][samp] = {par: {m: {st: (d[st][par][m]['mean'], d[st][par][m]['err']) for st in STATS
                                           if st in d and m in d[st][par]}
                                       for m, *_ in METHODS if m in d['all'][par]} for par in ('S8', 'Om')}
        out['real_data'][samp] = {}
        for sname, d in ii[key].items():
            if '|' in sname or sname == 'T2':
                continue
            e = ii[key].get(sname + '|MF_EDGE', {}).get('V0', {})
            out['real_data'][samp][sname] = {
                par: {m: {**{st: (d[st][par][m]['mean'], d[st][par][m]['std'], d[st][par][m]['err'])
                             for st in STATS if st in d and m in d[st][par]},
                          **({'V0c': (e[par][m]['mean'], e[par][m]['std'], e[par][m]['err'])} if e and m in e[par] else {})}
                      for m in ('HIST', 'WS', 'LPOr') if m in d['all'][par]} for par in ('S8', 'Om')}
    return out


PAR_LAB = {'S8': r'$\Delta S_8/\sigma(S_8)$', 'Om': r'$\Delta\Omega_{\rm m}/\sigma(\Omega_{\rm m})$'}


def fig_sc_replacement(save=True, real_set='bpref', name='sc_replacement_validation'):
    """Fisher-template diagnostic (707-simulation template; preliminary, not an inference) of the observed-SC treatment,
    S8 and Omega_m, every statistic and their combination ('all').
    Rows: (a) synthetic catalogues (truth known; error = error of the mean over 8 realisations), S8 and Om;
          (b) real catalogues, noise-only residual on identical inputs (set real_set; error = single-realisation
          scatter, error of the mean smaller by sqrt14), S8 and Om."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    num = replacement_numbers()
    fig, axs = plt.subplots(4, 4, figsize=(7.4, 7.2), sharex=True)
    x = np.arange(len(STATS))
    used = set()
    rows = [('in_model', 'S8'), ('in_model', 'Om'), ('real_data', 'S8'), ('real_data', 'Om')]
    for r, (kind, par) in enumerate(rows):
        for j, samp in enumerate(E2E):
            ax = axs[r, j]
            if kind == 'in_model':
                d = num['in_model'][samp][par]
                ms = [mm for mm in METHODS if mm[0] in d]
                for k, (m, lab, c, mk) in enumerate(ms):
                    v = np.array([d[m].get(st, (np.nan, np.nan))[:2] for st in STATS])
                    ax.errorbar(x + 0.17*(k - (len(ms) - 1)/2), v[:, 0], yerr=v[:, 1], fmt=mk, color=c, ms=3,
                                elinewidth=.6, capsize=0, mfc='none' if m == 'oracle' else c)
                    used.add(m)
            else:
                d = num['real_data'][samp].get(real_set, {}).get(par, {})
                ms = [mm for mm in METHODS if mm[0] in d]
                for k, (m, lab, c, mk) in enumerate(ms):
                    v = np.array([d[m].get(st, (np.nan,)*3) for st in STATS])
                    ax.errorbar(x + 0.22*(k - (len(ms) - 1)/2), v[:, 0], yerr=v[:, 1], fmt=mk, color=c, ms=3,
                                elinewidth=.6, capsize=0)
                    used.add(m)
            if r == 0:
                ax.set_title(samp.replace('DECADE ', '') + (r' (fracdet$\geq$0.3)' if 'DECADE' in samp else ''), fontsize=8)
            ax.axhline(0, color='0.5', lw=.5)
            ax.set_xticks(x)
            ax.set_xticklabels([STAT_LAB[s] for s in STATS], rotation=90, fontsize=6.5)
            ax.tick_params(length=2, labelsize=6.5)
            ax.axvline(len(STATS) - 1.5, color='0.7', lw=.5)
            ax.axvline(len(STATS) - 2.5, color='0.85', lw=.5, ls=':')
            ax.set_ylim(*((-2.8, 1.8) if par == 'S8' else (-2.0, 5.5)))
            if j > 0:
                ax.set_yticklabels([])
        axs[r, 0].set_ylabel(('(a) synthetic\n(truth known)\n' if kind == 'in_model' else '(b) real catalogues,\nnoise only\n')
                             + PAR_LAB[par], fontsize=7)
    fig.suptitle('Fisher-template diagnostic (template: 707 non-held-out archive simulations): noise residual projected '
                 'on the $\\Lambda$CDM response\n(preliminary diagnostic, not a posterior; end-to-end SBI with the '
                 'production lpor_v2 networks not yet run)', fontsize=7, y=1.0)
    h = [Line2D([], [], color=c, marker=mk, ls='none', ms=4, mfc='none' if m == 'oracle' else c, label=lab)
         for m, lab, c, mk in METHODS if m in used]
    fig.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=6.5, frameon=False)
    fig.tight_layout(h_pad=.3, w_pad=.3)
    if save:
        for ext in ('png', 'pdf'):
            fig.savefig(FIGDIR/f'{name}.{ext}', dpi=200, bbox_inches='tight')
    return fig


if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    outd = Path(__file__).resolve().parent
    if which in ('all', 'replacement'):
        fig_sc_replacement()
        fig_sc_replacement(real_set='b125', name='sc_replacement_validation_b125_internal')
        (outd/'replacement_numbers.json').write_text(json.dumps(replacement_numbers(), indent=1))
    if which in ('all', 'mtng'):
        summ = {}
        for c in ('DES', 'DECADE'):
            fig_sc_mtng(c)
            summ[c] = mtng_summary(c)
        (outd/'mtng_summary.json').write_text(json.dumps(summ, indent=1))
    print('done')


# ------------------------------------------------------------------------------------------------------------------
# Section 7: observed-density reconstruction of the production SC removal (recon/recon_fig_data.py products)
# ------------------------------------------------------------------------------------------------------------------
RECON = Path('/pscratch/sd/m/mgatti/sc_appendix_tmp/plan31/recon')
_PR = Path('/global/cfs/cdirs/m5099/des_decade_run_outputs/sc_noise_unified/v2/production')
RECON_PROD = {'DESY6': _PR/'sc_removal_DESY6.npz', 'BFD': _PR/'sc_removal_BFD.npz', 'NGC': _PR/'sc_removal_NGC_fd03.npz',
              'SGC': _PR/'sc_removal_SGC_fd03.npz'}
RECON_LAB = {'DESY6': 'DES Y6 Metadetection', 'BFD': 'DES Y6 BFD', 'NGC': 'DECADE NGC', 'SGC': 'DECADE SGC'}


def fig_sc_reconstruction(samples=('DESY6', 'NGC'), save=True, name='sc_reconstruction'):
    """Per sample (row): gnomonic 24-deg cut-outs (bin 2 of 4, NSIDE 256) of the observed count contrast
    N/lambda - 1 (no selection), the out-of-fold NN selection s_nn - 1, and the production LPO-r reconstruction
    delta^ of N/mu - 1 (mu = lambda s_nn); then the pixel correlation (NSIDE 128, jackknife errors over NSIDE-8 blocks)
    of every survey-property map with N/lambda - 1 (grey), N/mu - 1 (orange) and delta^ (blue), averaged over the 4
    tomographic bins; last panel: rms over the SP maps of the normalised cross-spectrum r_l(X, SP) per band, bins
    averaged; dashed: rms expected for uncorrelated Gaussian fields, 1/sqrt(f_sky sum_band (2l+1)); dotted (DECADE):
    the same statistic for a simulated Gower St density at the same pixels (independent of the SP maps: empirical null
    including the mask coupling).  Inputs read only (prep counts, selection fits, the research reference of the frozen production
    sc_removal products; consistency of mu and rhat with the products asserted in recon_fig_data.py)."""
    import matplotlib.pyplot as plt
    nrow = len(samples)
    fig = plt.figure(figsize=(11, 2.55*nrow))
    gs = fig.add_gridspec(nrow, 5, width_ratios=[1, 1, 1, 1.9, 1.15], wspace=.55, hspace=.42)
    col = {'obs': '0.55', 'aft': '#ff9f1c', 'dhat': '#1f4fd8'}
    lab = {'obs': r'$N/\lambda-1$ (no selection)', 'aft': r'$N/\mu-1$ (after selection)',
           'dhat': r'$\hat\delta$ (LPO-r reconstruction)'}
    for i, S in enumerate(samples):
        z = np.load(RECON/f'recon_{S}.npz', allow_pickle=True)
        for j, (k, t) in enumerate((('obs', r'$N/\lambda-1$'), ('sel', r'$s_{\rm nn}-1$'), ('dhat', r'$\hat\delta$'))):
            ax = fig.add_subplot(gs[i, j])
            m = z[f'cut|{k}']
            v = np.nanpercentile(np.abs(m), 98) if k != 'sel' else np.nanpercentile(np.abs(z['cut|obs']), 98)
            im = ax.imshow(m, origin='lower', cmap='RdBu_r', vmin=-v, vmax=v, extent=[-12, 12, -12, 12])
            ax.set_title(t, fontsize=8, pad=2)
            ax.tick_params(labelsize=5.5, length=2, pad=1)
            if j == 0:
                ax.set_ylabel(RECON_LAB[S] + '\n[deg]', fontsize=7.5)
            cb = fig.colorbar(im, ax=ax, fraction=.046, pad=.02)
            cb.ax.tick_params(labelsize=5, length=1.5)
        ax = fig.add_subplot(gs[i, 3])
        names = [str(n) for n in z['names']]
        x = np.arange(len(names))
        for o, k in enumerate(('obs', 'aft', 'dhat')):
            r = np.mean([z[f'r|{k}|{t}'] for t in range(4)], 0)
            e = np.sqrt(np.mean([z[f'rerr|{k}|{t}']**2 for t in range(4)], 0)/4)
            ax.bar(x + (o - 1)*.27, r, .27, color=col[k], yerr=e, error_kw=dict(lw=.5, capsize=0), label=lab[k])
        ax.axhline(0, color='k', lw=.4)
        ax.set_xticks(x)
        ax.set_xticklabels([n.replace('_WMEAN', '').replace('BDF_', '').replace('_SUM', '').replace('_4096', '').replace('SFD98_', '').replace('_STARS_GLT19.5', '*') for n in names],
                           rotation=90, fontsize=4.8)
        ax.tick_params(axis='y', labelsize=5.5, length=2, pad=1)
        ax.set_ylabel('pixel correlation with SP map', fontsize=6.5)
        if i == 0:
            ax.legend(fontsize=5.5, frameon=False, loc='upper right')
        ax = fig.add_subplot(gs[i, 4])
        bands = z['bands']
        lc = np.sqrt(bands[:-1]*bands[1:])
        for k in ('obs', 'aft', 'dhat', 'null'):
            if f'rl|{k}|0' not in z.files:
                continue
            rl = np.mean([np.sqrt(np.mean(z[f'rl|{k}|{t}']**2, 0)) for t in range(4)], 0)
            ax.plot(lc, rl, '-o' if k != 'null' else ':', ms=2.5, lw=1, color=col.get(k, 'k'),
                    label='simulated $\\delta$ (null)' if k == 'null' else None)
        if 'rl|null|0' in z.files:
            ax.legend(fontsize=5, frameon=False, loc='lower left')
        q = np.load(RECON_PROD[S])
        fsky = len(q['idx_0'])/(12*1024**2)
        nm = np.array([fsky*np.sum(2*np.arange(lo, hi) + 1) for lo, hi in zip(bands[:-1], bands[1:])])
        ax.plot(lc, 1/np.sqrt(nm), 'k--', lw=.7)
        ax.text(lc[-1], 1.15/np.sqrt(nm[-1]), 'uncorrelated\n(Gaussian)', fontsize=5, ha='right', va='bottom')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel(r'$\ell$', fontsize=7, labelpad=1)
        ax.set_ylabel(r'rms$_{\rm SP}\,|r_\ell(X,{\rm SP})|$', fontsize=6.5)
        ax.tick_params(labelsize=5.5, length=2, pad=1)
    if save:
        for ext in ('png', 'pdf'):
            fig.savefig(FIGDIR/f'{name}.{ext}', dpi=200, bbox_inches='tight')
    return fig


def recon_numbers(samples=('DESY6', 'BFD', 'NGC', 'SGC')):
    """rms over SP maps and bins of the pixel correlations (the numbers quoted in the appendix)."""
    out = {}
    for S in samples:
        z = np.load(RECON/f'recon_{S}.npz', allow_pickle=True)
        out[S] = {k: dict(rms_r=float(np.sqrt(np.mean([z[f'r|{k}|{t}']**2 for t in range(4)]))),
                          max_abs_r=float(np.max(np.abs([z[f'r|{k}|{t}'] for t in range(4)]))),
                          typical_err=float(np.sqrt(np.mean([z[f'rerr|{k}|{t}']**2 for t in range(4)]))),
                          rms_lowell_rl=float(np.mean([np.sqrt(np.mean(z[f'rl|{k}|{t}'][:, :3]**2)) for t in range(4)]))
                          if f'rl|{k}|0' in z.files else None)
                  for k in ('obs', 'aft', 'dhat', 'sel', 'null') if f'r|{k}|0' in z.files}
    return out


# ------------------------------------------------------------------------------------------------------------------
# Section 4: cosmological bias of every SC test (sec5_analysis.py 'clean' rows: template without test/fid sims)
# ------------------------------------------------------------------------------------------------------------------
SEC5 = Path('/pscratch/sd/m/mgatti/sc_appendix_tmp/plan31/sec5')
BIAS_STATS = ['mom2', 'k2', 'mom3', 'k3', 'k4', 'pdf', 'peaks', 'minima', 'V0', 'V1', 'V2', 'nocum', 'all']
BIAS_SAMPLES = [('DESY6', 'DES Y6', '#1f4fd8', 'o'), ('BFD', 'BFD', '#7fb3ff', 's'), ('NGC', 'DECADE NGC', '#d62728', 'D'),
                ('SGC', 'DECADE SGC', '#ff9f1c', '^')]
BIAS_COLS = [('T3|frac', 'Test 3: SC neglected\n(MTNG truth vs no-SC model; mapped)'),
             ('T1|frac', 'Test 1: model limitation\n(MTNG truth vs lpor_v2 at fitted $b$; mapped)'),
             ('T2|LPOr', 'Test 2: Wiener-filter replacement\n(Gower synthetic, truth known)'),
             ('RC|LPOr', 'Real catalogues: lpor_v2 noise only\n(consistency, not accuracy)')]


def fig_sc_cosmo_bias(save=True, name='sc_cosmo_bias', cols=BIAS_COLS):
    """dS8 and dOm (units of the marginalised Fisher sigma) per statistic and 'all' for the three SC tests, four samples.
    Compressed-Fisher projection with the response template and Ledoit-Wolf covariance rebuilt on the 707 non-held-out
    archive simulations (no test / fid), all nuisances marginalised.  Tests 1, 3: MTNG residuals mapped onto the
    production data vector by the fractional rule (map_mtng.py; approximate: different geometry, n(z), no mask);
    errors = paired error of the mean over the 2 patches x 4 noise draws of one MTNG octant (DES Y6/BFD share one
    MTNG residual, NGC/SGC another); grey: mean of MTNG truth vs truth with independent noise seeds through the same
    mapping (its mean is not zero; it is not a pass threshold; single-realisation scatter 1-2 sigma).  Test 2: residuals in the production space, errors = error of
    the mean over 8 realisations (4 observed universes x 2 target fields).  Test 3 has its own y scale; Tests 1 and 2
    share one."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    R = {S: json.loads((SEC5/f'sec5_{S}.json').read_text())['clean'] for S, *_ in BIAS_SAMPLES
         if (SEC5/f'sec5_{S}.json').exists()}
    fig, axs = plt.subplots(2, len(cols), figsize=(13.5, 4.8), sharex=True)
    x = np.arange(len(BIAS_STATS))
    ylim = {}
    for c, (key, title) in enumerate(cols):
        for r, par in enumerate(('S8', 'Om')):
            ax = axs[r, c]
            ax.axhspan(-0.3, 0.3, color='0.93', zorder=0)
            for k, (S, lab, col, mk) in enumerate(BIAS_SAMPLES):
                if S not in R:
                    continue
                y = np.array([R[S][g].get(key, {}).get(par, {}).get('shift', np.nan) for g in BIAS_STATS])
                e = np.array([R[S][g].get(key, {}).get(par, {}).get('err', np.nan) for g in BIAS_STATS])
                xx = x + 0.17*(k - 1.5)
                ax.errorbar(xx, y, yerr=e, fmt=mk, color=col, ms=3, lw=.7, capsize=0, zorder=3)
                if c > 0:
                    ylim[par] = max(ylim.get(par, 0.5), float(np.nanmax(np.abs(y) + np.nan_to_num(e))))
                fk = key.replace('T1', 'FL').replace('T3', 'FL')
                if fk != key:
                    yf = np.array([R[S][g].get(fk, {}).get(par, {}).get('shift', np.nan) for g in BIAS_STATS])
                    ax.plot(xx, yf, '_', color='0.55', ms=4, zorder=2)
            ax.axhline(0, color='0.4', lw=.5)
            ax.tick_params(labelsize=6, length=2, pad=1)
            if r == 0:
                ax.set_title(title, fontsize=7.5)
            if c in (0, 1):
                ax.set_ylabel({'S8': r'$\Delta S_8/\sigma(S_8)$', 'Om': r'$\Delta\Omega_{\rm m}/\sigma(\Omega_{\rm m})$'}[par],
                              fontsize=8)
            if r == 1:
                ax.set_xticks(x)
                ax.set_xticklabels([STAT_LAB.get(g, g) for g in BIAS_STATS], rotation=90, fontsize=6.5)
            ax.axvline(len(BIAS_STATS) - 2.5, color='0.7', lw=.5, ls=':')
    for r, par in enumerate(('S8', 'Om')):              # Tests 1 and 2 on a common scale; Test 3 on its own
        for c in range(1, len(cols)):
            axs[r, c].set_ylim(-1.1*ylim[par], 1.1*ylim[par])
        for c in range(2, len(cols)):
            axs[r, c].sharey(axs[r, 1])
    h = [Line2D([], [], color=col, marker=mk, ls='none', ms=4, label=lab) for _, lab, col, mk in BIAS_SAMPLES]
    h.append(Line2D([], [], color='0.55', marker='_', ls='none', ms=6, label='MTNG truth vs truth, independent seeds (mean; not a threshold)'))
    fig.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=5, fontsize=7, frameon=False,
               title='preliminary diagnostic: compressed-Fisher projection (template on 707 non-held-out archive simulations), not an '
               'end-to-end inference; shaded band: $\\pm0.3\\sigma$ guide only; Tests 1, 3 mapped from MTNG (approximate)',
               title_fontsize=7)
    fig.tight_layout(h_pad=.4, w_pad=.4)
    if save:
        for ext in ('png', 'pdf'):
            fig.savefig(FIGDIR/f'{name}.{ext}', dpi=200, bbox_inches='tight')
    return fig
