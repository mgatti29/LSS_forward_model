#!/usr/bin/env python3
"""Turn a selection (nbval_select.py select --out sel.json) into nbval_measure.py task lines for run_tasks.sh.

  python make_tasks.py sel.json --nproc 16 > tasks.txt
One line per run: gower --sim <sim_template.format(suite, run)> --out out/hyp_<suite>_<run>.npz --nproc N
Runs whose directory or density products do not exist are reported on stderr and skipped (nothing is guessed).
Runs whose control.par box (dBoxSize, nGrid) differs from the large box 1250 Mpc/h, 1350^3 are skipped too: at NERSC the
runsU/runsV directories hold 500 Mpc/h, 1000^3 runs with the same seeds and parameters that the label catalogue lists
as large boxes (found 2026-12-30), so the catalogue's box columns are not trusted.
"""
import re
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nbval_config as C   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('selection')
    ap.add_argument('--config', default=None)
    ap.add_argument('--nproc', type=int, default=16)
    ap.add_argument('--prefix', default=None, help='output name prefix (default: the config site, e.g. hypatia)')
    a = ap.parse_args()
    cfg = C.load(a.config)
    tmpl = C.need(cfg, 'sim_template')
    pre = a.prefix or cfg.get('site') or 'run'
    sel = json.loads(Path(a.selection).read_text())['runs']
    n = 0
    for r in sel:
        sim = Path(tmpl.format(suite=r['suite'], run=r['run']))
        if not (sim/'control.par').exists():
            print(f'missing {sim} (no control.par): skipped', file=sys.stderr)
            continue
        cp = (sim/'control.par').read_text()
        box = (float(re.search(r'^\s*dBoxSize\s*=\s*([0-9.eE+]+)', cp, re.M).group(1)),
               int(float(re.search(r'^\s*nGrid\s*=\s*([0-9.eE+]+)', cp, re.M).group(1))))
        if box != (1250.0, 1350):
            print(f'{sim}: control.par box {box[0]:g} Mpc/h, {box[1]}^3 is not the large box (1250, 1350^3): skipped',
                  file=sys.stderr)
            continue
        if not ((sim/'delta_1024.npy').exists() or any(sim.glob('particles_*_4096.parquet'))
                or any(sim.glob('run.*.lightcone.npy'))):
            print(f'no density products in {sim} (delta_1024.npy / particles_<step>_4096.parquet / '
                  f'run.<step>.lightcone.npy): skipped', file=sys.stderr)
            continue
        print(f'gower --sim {sim} --out out/{pre}_{r["suite"]}_{r["run"]}.npz --nproc {a.nproc}')
        n += 1
    print(f'{n}/{len(sel)} tasks', file=sys.stderr)


if __name__ == '__main__':
    main()
