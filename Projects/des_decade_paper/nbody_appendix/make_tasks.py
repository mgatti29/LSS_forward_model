#!/usr/bin/env python3
"""Turn a selection (nbval_select.py select --out sel.json) into nbval_measure.py task lines for run_tasks.sh.

  python make_tasks.py sel.json --nproc 16 > tasks.txt
One line per run: gower --sim <sim_template.format(suite, run)> --out out/hyp_<suite>_<run>.npz --nproc N
Runs whose directory or density products do not exist are reported on stderr and skipped (nothing is guessed).
"""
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
