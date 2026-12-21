#!/usr/bin/env python3
"""Manifests of the CosmoGrid auxiliary campaign (cg_aux_v1): one run directory per line, run_0 of each grid cosmology.

Tiers (cg_aux_v1.json 'selection'):
  500  : LCDM-production 5-D 'overlapping' cosmologies ordered by |w0 + 1|, then 5-D 'boundary' by |w0 + 1|, to 500
  1000 : tier 500 + wCDM-domain (6-D) overlapping, then boundary, ordered by d5, to 1000
  2500 : every grid cosmology (tier-1000 order first, then out-of-domain)
A run is listed only if compressed_shells.npz and pkd_halos.tar.gz are present and readable.

usage: python cg_make_manifest.py [--out manifests]
"""
import argparse
import csv
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSV = HERE.parent/'reports'/'coverage'/'cosmogrid_classes.csv'
ROOT = Path('/global/cfs/cdirs/des/cosmogrid/raw/grid')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=HERE/'manifests')
    ap.add_argument('--run', default='run_0')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(CSV)))
    for r in rows:
        r['dw'] = abs(float(r['w0']) + 1)
    key5 = {'overlapping': 0, 'boundary': 1, 'out-of-domain': 2}
    t500 = sorted([r for r in rows if r['class_lcdm5d'] != 'out-of-domain'],
                  key=lambda r: (key5[r['class_lcdm5d']], r['dw']))[:500]
    chosen = {r['cosmo'] for r in t500}
    rest6 = sorted([r for r in rows if r['cosmo'] not in chosen and r['class_wcdm6d'] != 'out-of-domain'],
                   key=lambda r: (key5[r['class_wcdm6d']], float(r['d5_wcdm6d'])))
    t1000 = t500 + rest6[:1000 - len(t500)]
    chosen = {r['cosmo'] for r in t1000}
    t2500 = t1000 + sorted([r for r in rows if r['cosmo'] not in chosen], key=lambda r: float(r['d5_wcdm6d']))
    for name, sel in (('500', t500), ('1000', t1000), ('2500', t2500)):
        ok = []
        for r in sel:
            d = ROOT/r['cosmo']/args.run
            if all(os.access(d/f, os.R_OK) for f in ('compressed_shells.npz', 'pkd_halos.tar.gz')):
                ok.append(str(d))
        (args.out/f'cg_aux_v1_tier{name}.txt').write_text('\n'.join(ok) + '\n')
        with open(args.out/f'cg_aux_v1_tier{name}_classes.csv', 'w') as fh:
            w = csv.writer(fh)
            w.writerow(['cosmo', 'class_lcdm5d', 'class_wcdm6d', 'Om', 's8', 'w0', 'S8'])
            for r in sel:
                w.writerow([r['cosmo'], r['class_lcdm5d'], r['class_wcdm6d'], r['Om'], r['s8'], r['w0'], r['S8']])
        print(name, len(ok), 'runs')


if __name__ == '__main__':
    main()
