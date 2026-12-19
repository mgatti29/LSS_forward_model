#!/usr/bin/env python3
"""Per-statistic nuisance posteriors on the observed data (exploratory, 2026-12-13).

One table per (sample, IA model in {nla, halo}); rows = statistics, columns = b_SC_0..3, IA parameters, baryons,
Omega_m, S8.  Each cell: data posterior mean +- std, then a flag:
   [<] / [>]   prior-boundary accumulation: data edge mass (outer 5% of the prior range) above the 95th percentile of
               the held-out simulation rows (infer_nuis.py edge_*_pct > 0.95);
   z           simulation-calibrated shift relative to mom2: z = (Delta_data - mu)/sd with Delta = mean_stat - mean_mom2
               over the matched held-out test rows (shifts.shift; sign: positive = statistic higher than mom2);
               '*' if the empirical two-sided p_param < 0.05, '**' if < 0.01 (resolution ~1/78 simulations).
Group-level shift p (Mahalanobis over the group's parameters) is listed below each table.
S8 = sigma_8 sqrt(Omega_m/0.3) is computed from the posterior samples for the data and from the posterior means of
(Omega_m, sigma_8) for the test rows (used only for the null of the S8 shift).
Also: held-out posterior/prior std of b_SC per statistic (does the statistic constrain b_SC on simulations?) and the
observed-data posterior correlations corr(b_SC_t, IA_1), corr(b_SC_t, IA_2) from the scia group.
Outputs ROOT/stats_v1/report/single_stat/{tables.md, tables.json}."""
import json

import numpy as np

import sbim
from shifts import shift

NUIS = sbim.ROOT / 'stats_v1' / 'nuis'
OUT = sbim.ROOT / 'stats_v1' / 'report' / 'single_stat'
OUT.mkdir(parents=True, exist_ok=True)
SAMPLES = ['DESY6', 'BFD', 'SGC', 'NGC']
STATS = ['mom2', 'mom3', 'peaks', 'pdf', 'minkowski', 'mom2+mom3', 'mom2+peaks', 'mom2+pdf', 'mom2+minkowski',
         'mom3+peaks+pdf+minkowski']
SHORT = {'mom3+peaks+pdf+minkowski': 'allNG (ref.)', 'mom2+mom3': 'mom2+mom3 (ref.)'}
IA = {'nla': ['A_IA', 'eta_IA'], 'halo': ['IA_a_c', 'IA_eta_c', 'IA_A_s', 'IA_eta_s']}
BAR = ['log10_M_c', 'theta_ej', 'eta']
LAB = {'IA_a_c': 'a_c', 'IA_eta_c': 'eta_c', 'IA_A_s': 'A_s', 'IA_eta_s': 'eta_s', 'log10_M_c': 'logM_c'}


def run(S, st, ia):
    d = NUIS / f'{S}__{st}__{ia}'
    return d if (d / 'results.json').exists() else None


def group_data(d, g):
    g_ = g.replace(':', '_')
    t = np.load(d / f'test_{g_}.npz')
    z = np.load(d / f'data_samples_{g_}.npz')
    return t, z


def with_s8(t, z):
    """append S8 to test means and data samples of the cos group."""
    m = t['mean']
    tm = np.c_[m, m[:, 1] * np.sqrt(m[:, 0] / .3)]
    x = z['samples']
    xs = np.c_[x, x[:, 1] * np.sqrt(x[:, 0] / .3)]
    return tm, xs


def cell(mean, std, edge, zz, p):
    s = f'{mean:.3f}±{std:.3f}'
    if edge:
        s += f' [{edge}]'
    if zz is not None:
        s += f' z{zz:+.1f}' + ('**' if p < .01 else '*' if p < .05 else '')
    return s


def main():
    res, md = {}, ['# Per-statistic observed-data posteriors (exploratory; mock SC noise issues open)\n',
                   'Cell: data mean±std; [<]/[>] prior-edge accumulation beyond the 95th percentile of held-out sims; '
                   'z = simulation-calibrated shift vs mom2 (positive = higher than mom2), * p<0.05, ** p<0.01 '
                   '(about 1/78 resolution, many comparisons: isolated * expected by chance).\n']
    for S in SAMPLES:
        for ia in ('nla', 'halo'):
            groups = [('sc', f'sc:{S}', [f'{S}:bias_sc_{b}' for b in range(4)]), ('ia', 'ia', IA[ia]),
                      ('bar', 'bar', BAR), ('cos', 'cos', ['Omega_m', 'S8'])]
            cols = [n for _, _, ns in groups for n in ns]
            ref = run(S, 'mom2', ia)
            tab, gp, stdr, corr = {}, {}, {}, {}
            for st in STATS:
                d = run(S, st, ia)
                if d is None:
                    continue
                r = json.load(open(d / 'results.json'))
                row, gpr = {}, {}
                for key, g, names in groups:
                    if g not in r['groups']:
                        continue
                    v = r['groups'][g]
                    t, z = group_data(d, g)
                    gn = list(z['names'])
                    if key == 'cos':
                        tm, xs = with_s8(t, z)
                        gn = gn + ['S8']
                        edge_pct = dict(zip(gn, zip(v['data']['edge_lo_pct'] + [0], v['data']['edge_hi_pct'] + [0])))
                    else:
                        tm, xs = t['mean'], z['samples']
                        edge_pct = dict(zip(gn, zip(v['data']['edge_lo_pct'], v['data']['edge_hi_pct'])))
                    sh = None
                    if ref is not None and st != 'mom2':
                        tr, zr = group_data(ref, g)
                        if key == 'cos':
                            tmr, xsr = with_s8(tr, zr)
                        else:
                            tmr, xsr = tr['mean'], zr['samples']
                        keep = [gn.index(n) for n in gn if n not in ('sigma_8',) or key != 'cos']
                        if key == 'cos':
                            keep = [gn.index('Omega_m'), gn.index('S8')]
                        ok = np.all(np.isfinite(tm[:, keep]), 1) & np.all(np.isfinite(tmr[:, keep]), 1)
                        A = (tm[ok][:, keep], xs[:, keep].mean(0), (t['sim'] * 100 + t['task'])[ok],
                             [gn[k] for k in keep])
                        B = (tmr[ok][:, keep], xsr[:, keep].mean(0), (tr['sim'] * 100 + tr['task'])[ok],
                             [gn[k] for k in keep])
                        sh = shift(A, B)
                        gpr[key] = dict(p=sh['p'], n_null=sh['n_null'], n_dropped_nan=int((~ok).sum()))
                    for n in names:
                        j = gn.index(n)
                        lo, hi = edge_pct[n]
                        edge = '<' if lo > .95 else '>' if hi > .95 else ''
                        zz = p = None
                        if sh is not None and n in sh['params']:
                            k = sh['params'].index(n)
                            zz, p = sh['z'][k], sh['p_param'][k]
                        row[n] = dict(mean=float(xs[:, j].mean()), std=float(xs[:, j].std()), edge=edge, z=zz, p=p,
                                      test_std_ratio=(v['std_ratio'][j] if j < len(v['std_ratio']) else None),
                                      marg68=(v['marg68'][j] if j < len(v['marg68']) else None))
                tab[st], gp[st] = row, gpr
                stdr[st] = [row[f'{S}:bias_sc_{b}']['test_std_ratio'] for b in range(4)] if f'{S}:bias_sc_0' in row else None
                f = d / f'data_samples_scia_{S}.npz'
                if f.exists():
                    z = np.load(f)
                    nm = list(z['names'])
                    C = np.corrcoef(z['samples'].T)
                    corr[st] = {IA[ia][k]: [float(C[nm.index(f'{S}:bias_sc_{b}'), nm.index(IA[ia][k])])
                                            for b in range(4)] for k in range(2)}
            res[f'{S}_{ia}'] = dict(table=tab, group_p=gp, test_std_ratio_bsc=stdr, corr_sc_ia=corr)
            hdr = ['b_SC_0', 'b_SC_1', 'b_SC_2', 'b_SC_3'] + [LAB.get(n, n) for n in IA[ia]] + \
                  [LAB.get(n, n) for n in BAR] + ['Omega_m', 'S8']
            md += [f'\n## {S}, {ia.upper()} IA training\n', '| statistic | ' + ' | '.join(hdr) + ' |',
                   '|' + '---|' * (len(hdr) + 1)]
            for st, row in tab.items():
                md.append(f'| {SHORT.get(st, st)} | ' + ' | '.join(
                    cell(row[n]['mean'], row[n]['std'], row[n]['edge'], row[n]['z'], row[n]['p']) if n in row else '–'
                    for n in cols) + ' |')
            md.append('\nGroup shift p vs mom2 (sc / ia / bar / cos):  ' + '; '.join(
                f"{SHORT.get(st, st)} " + '/'.join(f"{gp[st][k]['p']:.3f}" if k in gp[st] else '–'
                                                   for k in ('sc', 'ia', 'bar', 'cos'))
                for st in tab if st != 'mom2'))
            nan = {st: gp[st]['sc']['n_dropped_nan'] for st in tab if 'sc' in gp.get(st, {}) and gp[st]['sc']['n_dropped_nan']}
            if nan:
                md.append(f'\nTest rows dropped for NaN posterior means (all samples outside the prior box): {nan}')
            md.append('\nHeld-out posterior/prior std of b_SC_0..3 (1 = no information on simulations):  ' + '; '.join(
                f"{SHORT.get(st, st)} " + '/'.join(f'{x:.2f}' for x in v) for st, v in stdr.items() if v))
            md.append(f'\nObserved-data corr(b_SC_t, {LAB.get(IA[ia][0], IA[ia][0])}) and corr(b_SC_t, '
                      f'{LAB.get(IA[ia][1], IA[ia][1])}), t = 0..3 (scia group):  ' + '; '.join(
                f"{SHORT.get(st, st)} " + ' / '.join(','.join(f'{x:+.2f}' for x in c[k]) for k in IA[ia][:2])
                for st, c in corr.items()))
    (OUT / 'tables.md').write_text('\n'.join(md) + '\n')
    sbim.save_json(res, OUT / 'tables.json')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
