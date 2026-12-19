#!/usr/bin/env python3
"""Coverage of the frozen extrema edges and PDF range across cosmologies (check before freezing the products).

Reads measure_mocks.py outputs (stats_*.npz) of simulations spanning the prior and reports, per sample, tomographic
combination, smoothing scale and kind (peaks, minima, pdf):
  extrema: fraction of all extrema outside the frozen edges, 1 - sum(histogram)/n_extrema (peaks/totals);
  pdf:     fraction of mask pixels outside [-4, 4] fiducial rms (underflow + overflow).
Summaries over mocks (mean, 95th percentile, max) and the worst mocks with their cosmology; JSON + text report.

usage: coverage_report.py OUT_PREFIX ROOT [ROOT ...] [--sets DESY6 BFD SGC NGC] [--flag 0.05]
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def stats_files(root):
    root = Path(root)
    files = sorted(root.glob('stats_*.npz')) or sorted(root.glob('*/*/stats_*.npz'))
    if not files:
        sys.exit(f'no stats_*.npz in {root} or {root}/<suite>/<run>/')
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out_prefix')
    ap.add_argument('roots', nargs='+')
    ap.add_argument('--sets', nargs='+', default=['DESY6', 'BFD', 'SGC', 'NGC'])
    ap.add_argument('--flag', type=float, default=0.05, help='report (set, combination, scale, kind) whose max outside fraction exceeds this')
    args = ap.parse_args()

    frac = defaultdict(list)           # (set, kind, field, scale) -> [fraction per mock]
    mocks, hashes = [], defaultdict(set)
    for f in (f for r in args.roots for f in stats_files(r)):
        with np.load(f, allow_pickle=False) as z:
            if not all(f'{s}/peaks/values' in z.files and f'{s}/pdf/values' in z.files for s in args.sets):
                continue
            meta = json.loads(str(z['meta/json']))
            p0 = f'params/{args.sets[0]}/'
            cos = {k: float(z[p0 + k]) for k in ('Omega_m', 'sigma_8', 'w0', 'wa') if p0 + k in z.files}
            if 'Omega_m' in cos and 'sigma_8' in cos:
                cos['S8'] = cos['sigma_8']*np.sqrt(cos['Omega_m']/0.3)
            mocks.append(dict(sim_id=meta['sim_id'], model=meta['model'], baryon=meta['baryon'], rotation=meta['rotation'], **cos))
            i = len(mocks) - 1
            for s in args.sets:
                hashes[s, 'peaks'].add(str(z[f'{s}/peaks/config_hash']))
                hashes[s, 'pdf'].add(str(z[f'{s}/pdf/config_hash']))
                inrange = defaultdict(float)
                for v, lab in zip(z[f'{s}/peaks/values'], z[f'{s}/peaks/labels']):
                    kind, field, scale, _ = lab.split('|')
                    inrange[kind, field, scale] += v
                for v, lab in zip(z[f'{s}/peaks/totals'], z[f'{s}/peaks/totals_labels']):
                    kind, field, scale = lab.split('|')
                    kind = kind[2:]                   # n_peaks -> peaks
                    frac[s, kind, field, scale].append((1 - inrange[kind, field, scale]/v if v else 0.0, i))
                uo = defaultdict(float)
                for v, lab in zip(z[f'{s}/pdf/values'], z[f'{s}/pdf/labels']):
                    if lab.startswith('pdf_under|') or lab.startswith('pdf_over|'):
                        _, field, scale = lab.split('|')
                        uo[field, scale] += v
                for (field, scale), v in uo.items():
                    frac[s, 'pdf', field, scale].append((v, i))
    if not mocks:
        sys.exit('no complete stats file')
    for k, h in hashes.items():
        if len(h) > 1:
            sys.exit(f'{k}: several configuration hashes {sorted(h)} (mixed products)')

    rows, flagged = [], []
    for (s, kind, field, scale), v in sorted(frac.items()):
        x = np.array([a for a, _ in v])
        worst = v[int(np.argmax(x))][1]
        r = dict(set=s, kind=kind, field=field, scale=int(scale), mean=float(x.mean()), p95=float(np.percentile(x, 95)),
                 max=float(x.max()), worst_mock=mocks[worst])
        rows.append(r)
        if r['max'] > args.flag:
            flagged.append(r)
    summ = {}
    for s in args.sets:
        for kind in ('peaks', 'minima', 'pdf'):
            sel = [r for r in rows if r['set'] == s and r['kind'] == kind]
            summ[f'{s}/{kind}'] = dict(mean=float(np.mean([r['mean'] for r in sel])),
                                      max_p95=float(np.max([r['p95'] for r in sel])),
                                      max=float(np.max([r['max'] for r in sel])))
    om = [m.get('Omega_m', np.nan) for m in mocks]
    s8 = [m.get('S8', np.nan) for m in mocks]
    rep = dict(n_mocks=len(mocks), n_sims=len({m['sim_id'] for m in mocks}),
               Omega_m_range=[float(np.nanmin(om)), float(np.nanmax(om))], S8_range=[float(np.nanmin(s8)), float(np.nanmax(s8))],
               config_hashes={f'{k[0]}/{k[1]}': sorted(h) for k, h in hashes.items()},
               summary=summ, flag_threshold=args.flag, n_flagged=len(flagged), flagged=flagged, rows=rows)
    Path(args.out_prefix + '.json').write_text(json.dumps(rep, indent=1, default=float) + '\n')
    lines = [f"{rep['n_mocks']} mocks from {rep['n_sims']} simulations; Omega_m {rep['Omega_m_range']}, S8 {rep['S8_range']}",
             'fraction outside the frozen range (mean over combinations and scales of the mock mean | max over them of the 95th percentile | max):']
    lines += [f'  {k:16s} {v["mean"]:.4f} | {v["max_p95"]:.4f} | {v["max"]:.4f}' for k, v in summ.items()]
    lines.append(f'{len(flagged)} (set, combination, scale, kind) with max > {args.flag}:')
    for r in sorted(flagged, key=lambda r: -r['max'])[:40]:
        w = r['worst_mock']
        lines.append(f"  {r['set']:6s} {r['kind']:6s} {r['field']:28s} {r['scale']:4d}'  mean {r['mean']:.4f} p95 {r['p95']:.4f} "
                     f"max {r['max']:.4f}  ({w['sim_id']} {w['model']} b{w['baryon']} r{w['rotation']}, "
                     f"Om {w.get('Omega_m', np.nan):.3f} S8 {w.get('S8', np.nan):.3f})")
    Path(args.out_prefix + '.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
