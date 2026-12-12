#!/usr/bin/env python3
"""Table of held-out results of every ROOT/infer/*/results.json -> ROOT/infer_summary.{json,txt}.
Columns per evaluation IA model (nla, halo test rows): NLL of true (Om,s8) (physical; lower better) +- s.e.,
mean posterior sigma(Om, s8, S8), 68/95% HPD coverage; and the near-fiducial sims."""
import json
import sbim
rows = []
for f in sorted((sbim.ROOT / 'infer').glob('*/results.json')):
    r = json.load(open(f))
    rows.append(r)
lines = []
hdr = f"{'run':78s} | {'eval':4s} {'NLL':>7s} {'se':>5s} {'sOm':>6s} {'ss8':>6s} {'sS8':>6s} {'c68':>4s} {'c95':>4s} | fid sS8"
lines.append(hdr)
for r in rows:
    for ev in ('nla', 'halo'):
        t = r['test'][ev]
        fd = r['fid'][ev]
        lines.append(f"{r['name'][:78]:78s} | {ev:4s} {t['nll']:7.3f} {t['nll_se']:5.3f} {t['sigma'][0]:6.4f} {t['sigma'][1]:6.4f} "
                     f"{t['sigma'][2]:6.4f} {t['cov68']:4.2f} {t['cov95']:4.2f} | {fd['sigma'][2]:.4f}")
open(sbim.ROOT / 'infer_summary.txt', 'w').write('\n'.join(lines) + '\n')
sbim.save_json(rows, sbim.ROOT / 'infer_summary.json')
print('\n'.join(lines))
