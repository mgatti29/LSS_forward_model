#!/usr/bin/env python3
"""Summary statistics of the observed DES Y6 / DECADE maps with the mock measurement engine.

The data maps of make_data_maps.py (DATA_DIR/data_<SAMPLE>.npy) are measured by measure_mocks.run_task, i.e. the same
code path, configuration and frozen products as the mocks (mass mapping, masks, smoothing, combinations, estimators,
peak edges and PDF normalisation, ordering and labels).  The only change to the configuration: every shear
observable reads data_<OBS>.npy and is in the catalogue frame (no rotation, permutation or reflection).  Nothing is
derived from the data: missing products are an error.

Output: OUT/<name>/stats_data_b0_r0.npz (DATA_DIR's last two path parts as <name>, as for a simulation), the
measure_mocks format: <set>/<stat>/{values, labels, config_hash} plus
  <set>/<stat>/mock_config_hash   hash of the same (set, statistic) in the mock configuration: the definition the
                                  mock data vectors of collect_stats.py carry (they differ only in file/frame entries)
  <set>/<stat>/definition_hash    hash of the definition without input file names and frames, equal for data and mocks
  data/provenance                 data_provenance of every sample used (catalogue paths, sha256, estimator, sign)

All four catalogues are unblinded (user, 2026-12-05): no blinding step.

usage: measure_data.py DATA_DIR [--config config/measure.json] [--sets DESY6 BFD SGC NGC] [--stats ...] --out OUT
                       [--scratch DIR] [--rerun]
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure_mocks as mm  # noqa: E402

MODEL, BARYON, ROT = 'data', 0, 0


def data_config(cfg):
    """The mock configuration with every shear observable reading the data map in the catalogue frame."""
    d = copy.deepcopy(cfg)
    for name, o in d['observables'].items():
        if o['kind'] == 'shear':
            o.update(file=f'data_{name}.npy', frame='catalogue')
    return d


def definition(cfg, s, names, x):
    c = mm.stat_config(cfg, s, names, x)
    c['observables'] = {k: {a: b for a, b in v.items() if a not in ('file', 'frame')} for k, v in c['observables'].items()}
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('data_dir')
    ap.add_argument('--config', default=str(HERE/'config/measure.json'))
    ap.add_argument('--sets', nargs='+')
    ap.add_argument('--stats', nargs='+', default=list(mm.CPU_STATS))
    ap.add_argument('--out', required=True)
    ap.add_argument('--scratch')
    ap.add_argument('--rerun', action='store_true')
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    dcfg = data_config(cfg)
    sets = args.sets or [k for k, v in cfg['sets'].items() if v.get('default', True)]
    for s in sets:
        obs = {o for n in cfg['sets'][s]['fields'] for o in mm.parse_field(n)[0]}
        if any(cfg['observables'][o]['kind'] != 'shear' for o in obs):
            sys.exit(f'set {s}: only shear observables have data maps (no observed CMB lensing input)')
    if 'i3pcf' in args.stats or mm.REFERENCE in args.stats:
        sys.exit('measure_data.py: CPU statistics only (the reference pass and i3pcf are mock-only here)')
    missing = sorted({str(p) for s in sets for x in args.stats if x in ('peaks', 'pdf')
                      for p in mm.stat_products(cfg, s, x).values() if not p.exists()})
    if missing:
        sys.exit('missing configuration products (never derived from the data):\n  ' + '\n  '.join(missing))

    mock = mm.Mock(args.data_dir, MODEL, BARYON, ROT, dcfg)
    mm.run_task(mock, dcfg, sets, args.stats, args, mm.code_version())
    path = mm.output_path(mock, args.out)
    entries = mm.read_existing(path)
    prov = {}
    for s in sets:
        names = cfg['sets'][s]['fields']
        for o in {o for n in names for o in mm.parse_field(n)[0]}:
            prov[o] = mock.data(o).get('data_provenance')
        for x in args.stats:
            if f'{s}/{x}/values' not in entries:
                continue
            entries[f'{s}/{x}/mock_config_hash'] = np.asarray(mm.sha(json.dumps(mm.stat_config(cfg, s, names, x), sort_keys=True)))
            dh = {mm.sha(json.dumps(definition(c, s, names, x), sort_keys=True)) for c in (cfg, dcfg)}
            assert len(dh) == 1, 'data and mock definitions differ beyond file names and frames'
            entries[f'{s}/{x}/definition_hash'] = np.asarray(dh.pop())
    old = json.loads(str(entries['data/provenance'])) if 'data/provenance' in entries else {}
    entries['data/provenance'] = np.asarray(json.dumps({**old, **prov}, default=str))
    mm.write_atomic(path, entries)
    print(f'{path}: {sorted(k for k in entries if k.endswith("/values"))}')


if __name__ == '__main__':
    main()
