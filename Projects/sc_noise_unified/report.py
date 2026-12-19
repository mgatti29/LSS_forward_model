"""Summary tables and plots of the unified SC noise prototype (analytic sweep, Monte Carlo, IA).
Writes OUT/REPORT_tables.md and plots to /global/u2/m/mgatti/LSS_forward_model/Projects/sc_noise_unified/plots/."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = '/global/cfs/cdirs/m5099/des_decade_run_outputs/sc_noise_unified/v1'
PL = '/global/u2/m/mgatti/LSS_forward_model/Projects/sc_noise_unified/plots'
os.makedirs(PL, exist_ok=True)
SAMPLES = ['DESY6', 'BFD', 'SGC', 'NGC']
COL = {'A': '#77756c', 'B': '#2a78d6', 'C_data': '#eb6834'}
L = []


def p(s=''):
    L.append(s)


# ---------------------------------------------------------------- analytic: cosmology dependence
p('## Analytic sweep: global expected noise moments relative to the catalogue (rotation 0)\n')
fig, axs = plt.subplots(2, 4, figsize=(16, 7), sharex=True)
for j, smp in enumerate(SAMPLES):
    f = f'{OUT}/analytic_{smp}.json'
    if not os.path.exists(f):
        continue
    rows = json.load(open(f))
    s8sims = [r for r in rows if r['sim'].startswith('runsdsigma8') or r['sim'] == 'fid_1_big']
    p(f'### {smp}\n')
    p('| b | s | bin | dln(2nd)/dσ8 A | B | dln(4th)/dσ8 A | B | C_data | γ_C (fid) | F² range C (fid) | C_sc mod. kept | D≤0 frac (max) |')
    p('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for b in sorted({r['b'] for r in rows}):
        for s in sorted({r['s'] for r in rows}):
            for t in range(4):
                sel = [r for r in s8sims if r['b'] == b and r['s'] == s and r['bin'] == t and r['sim'] != 'fid_1_big']
                if len(sel) < 2:
                    continue
                s8 = np.array([r['sigma8'] for r in sel])
                fit = lambda key, k: np.polyfit(s8, np.log([r[key]['ratios'][k] for r in sel]), 1)[0]
                fid = [r for r in rows if r['sim'] == 'fid_1_big' and r['b'] == b and r['s'] == s and r['bin'] == t][0]
                dmax = max(r['frac_D_le0'] for r in rows if r['b'] == b and r['s'] == s and r['bin'] == t)
                p(f"| {b} | {s} | {t} | {fit('A', 0):+.3f} | {fit('B', 0):+.3f} | {fit('A', 1):+.3f} | {fit('B', 1):+.3f} | "
                  f"{fit('C_data', 1):+.3f} | {fid['C_data']['gamma']:+.4f} | {fid['C_data']['F2_min']:.2f}-{fid['C_data']['F2_max']:.2f} | "
                  f"{fid['C_sc']['mod_slope']:.2f} | {dmax:.1e} |")
                if s == 0.8 and t in (0, 3):
                    for k, key in enumerate(['A', 'B', 'C_data']):
                        for row_i, mom in enumerate((0, 1)):
                            y = [r[key]['ratios'][mom] for r in sel]
                            axs[row_i, j].plot(s8, y, 'o-' if t == 0 else 's--', color=COL[key], ms=3, lw=1,
                                               alpha=0.35 + 0.65 * (b / 2.0),
                                               label=f'{key} bin{t}' if (b == 1.7 and row_i == 0 and j == 0) else None)
    p()
    axs[0, j].set_title(smp)
    axs[1, j].set_xlabel('σ8 (matched-seed derivative sims)')
axs[0, 0].set_ylabel('⟨x⟩ mock / catalogue')
axs[1, 0].set_ylabel('⟨x²⟩ mock / catalogue')
axs[0, 0].legend(fontsize=7, frameon=False)
for a in axs.flat:
    a.axhline(1, color='k', lw=0.5)
plt.tight_layout()
plt.savefig(f'{PL}/cosmology_dependence.png', dpi=120)
plt.close()

# ---------------------------------------------------------------- Monte Carlo
p('## Monte Carlo validation (Fiducial/1_big, 4 rotations; smoothed E on 2)\n')
for smp in SAMPLES:
    f = f'{OUT}/mc_{smp}.json'
    if not os.path.exists(f):
        continue
    mc = json.load(open(f))
    p(f'### {smp}\n')
    if 'reproduction' in mc:
        p('make_WL_sample reproduction (config A): ' + ', '.join(
            f"bin {r['bin']}: max|Δ| {r['max_abs_diff']:.1e} (rms {r['rms_prod']:.3f})" for r in mc['reproduction']) + '\n')
    p('| bin | b,s | cfg | ⟨x⟩/ref meas (pred) | ⟨x²⟩/ref meas (pred) | tail>5σ /ref | var E 3′/12′/48′ /ref | exc. kurt E 3′/12′/48′ (ref) | corr(mod,κ) 48′ |')
    p('|---|---|---|---|---|---|---|---|---|')
    for bb in mc['bins']:
        for case in bb['cases']:
            ref = case['real']
            mref = np.mean([r['ref']['mx'] for r in ref])
            m2ref = np.mean([r['ref']['mx2'] for r in ref])
            for cfg, pk in (('A', 'A_expected'), ('B', 'B_expected'), ('Cd', 'Cd_expected'), ('Cs', 'Cs_expected')):
                if cfg not in ref[0]:
                    continue
                mx = np.mean([r[cfg]['mx'] for r in ref]) / mref
                mx2 = np.mean([r[cfg]['mx2'] for r in ref]) / m2ref
                pred = case.get(pk, case['B_expected'])
                tl = np.mean([r[cfg]['tail5'] for r in ref]) / max(np.mean([r['ref']['tail5'] for r in ref]), 1e-12)
                E = [r for r in ref if 'E' in r[cfg]]
                if E:
                    var = [np.mean([r[cfg]['E'][str(sc)]['var'] / r['ref']['E'][str(sc)]['var'] for r in E]) for sc in mc['scales']]
                    ku = [np.mean([r[cfg]['E'][str(sc)]['kurt'] for r in E]) for sc in mc['scales']]
                    kr = [np.mean([r['ref']['E'][str(sc)]['kurt'] for r in E]) for sc in mc['scales']]
                    vs = '/'.join(f'{v:.3f}' for v in var)
                    ks = '/'.join(f'{k:.3f}' for k in ku) + ' (' + '/'.join(f'{k:.3f}' for k in kr) + ')'
                else:
                    vs = ks = '-'
                ck = case.get(f'corr_mod_kappa_{cfg if cfg != "A" else "B"}_48', np.nan)
                p(f"| {bb['bin']} | {case['b']},{case['s']} | {cfg} | {mx:.4f} ({pred[0]:.4f}) | {mx2:.4f} ({pred[1]:.4f}) | {tl:.2f} | {vs} | {ks} | {ck:+.3f} |")
    p()

# PDF plot for the extreme case
fig, axs = plt.subplots(1, 4, figsize=(16, 3.6))
for j, smp in enumerate(SAMPLES):
    f = f'{OUT}/mc_{smp}.json'
    if not os.path.exists(f):
        continue
    mc = json.load(open(f))
    edges = np.array(mc['edges'])
    cen = 0.5 * (edges[1:] + edges[:-1])
    case = mc['bins'][0]['cases'][-1]
    ref = np.sum([r['ref']['hist'] for r in case['real']], axis=0)
    for cfg in ('A', 'B', 'Cd', 'Cs'):
        if cfg in case['real'][0]:
            h = np.sum([r[cfg]['hist'] for r in case['real']], axis=0)
            axs[j].plot(cen, (h + 1) / (ref + 1), label=cfg, lw=1)
    axs[j].set_yscale('log')
    axs[j].set_title(f'{smp} bin 0, b={case["b"]}, s={case["s"]}')
    axs[j].set_xlabel('e / σ')
axs[0].set_ylabel('PDF mock / rotated data')
axs[0].legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.savefig(f'{PL}/pdf_ratio_bin0.png', dpi=120)
plt.close()

# ---------------------------------------------------------------- IA
f = f'{OUT}/ia_check_DESY6.json'
if os.path.exists(f):
    ia = json.load(open(f))
    p('## Halo IA (DES Y6, f_c = 0.7)\n')
    p('| marks | b,s | bin | cfg | capped frac | IA share of white | total white / budget | budget / data | coherent IA power kept | MC ⟨x⟩, ⟨x²⟩ with IA (noise only) |')
    p('|---|---|---|---|---|---|---|---|---|---|')
    for r in ia['rows']:
        m = r['mc_2nd_4th_with_ia_and_noise_only']
        p(f"| {r['marks']} | {r['b']},{r['s']} | {r['bin']} | {r['config']} | {r['frac_capped']:.4f} | {r['ia_share_white']:.3f} | "
          f"{r['total_white_over_budget']:.5f} | {r['budget_over_data']:.4f} | {r['coh_power_kept']:.3f} | {m[0]:.4f}, {m[1]:.4f} ({m[2]:.4f}, {m[3]:.4f}) |")
open(f'{OUT}/REPORT_tables.md', 'w').write('\n'.join(L))
print('\n'.join(L))
