#!/usr/bin/env python3
"""Release check of transferred mocks: may a simulation's mock files be deleted on this cluster?

A simulation is released only when EVERY statistic assigned to this cluster (the campaign plan) is complete for EVERY
task (IA model x baryon draw x rotation): the output entry exists, carries the configuration hash of the current
definition (the drivers' own hashes: measure_mocks.stat_config, measure_gpu.family_hash) and its values are finite.
The CPU (measure_mocks.py -> stats_*.npz) and GPU (measure_gpu.py -> stats_gpu_*.npz) campaigns of one cluster are
checked together, so a sim measured by one driver is never deleted before the other has finished.

Never deletes anything.  Writes, per released simulation, <out>/<suite>/<run>/release.json (plan, hashes, time) and
prints the released and the incomplete simulations (with the first missing items); --list FILE writes the released
simulation directories, one per line, for the site's deletion step (e.g. xargs rm -r after a final look).

Plan (JSON): {"config": "config/measure.json",
              "cpu": {"out": "$STATS_BASE/production", "sets": ["DESY6", "BFD", "SGC", "NGC"],
                      "stats": ["moments", "cumulants", "peaks", "minkowski", "pdf",
                                "minkowski_corrected"]},                         # or null: not here
              "gpu": {"out": "$STATS_BASE/production", "sets": [...], "stats": ["dst"]},        # i3pcf when adopted
              "models": ["halo", "nla"], "baryons": [0, 1], "rots": [0, 1, 2, 3]}
usage: release_check.py PLAN.json SIM_DIR [SIM_DIR ...] [--list FILE] [--no-write]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure_mocks as mm   # noqa: E402
import measure_gpu as mg    # noqa: E402


def expected(cfg, part, kind):
    """[(set, entry, hash)] a driver must have written for one task (task independent)."""
    out = []
    for st in part['sets']:
        names = cfg['sets'][st]['fields']
        if kind == 'cpu':
            allowed = cfg['sets'][st].get('stats', mm.CPU_STATS + ('i3pcf',))
            for x in part['stats']:
                if x in allowed:
                    out.append((st, x, mm.sha(json.dumps(mm.stat_config(cfg, st, names, x), sort_keys=True))))
        else:
            s = mg.dst_settings(cfg)
            if 'dst' in part['stats']:
                for f in s['families']:
                    out.append((st, f'dst_{s["wavelet"]}_{f}', mg.family_hash(cfg, st, names, f, s)))
            if 'i3pcf' in part['stats']:                 # GPU i3PCF: one entry per aperture scale, own file
                from LSS_forward_model.i3pcf import SCALES
                out += [(st, f'i3pcf_{t}', mg.i3pcf_scale_hash(cfg, st, names, t)) for t in SCALES]
    return out


def check_task(mock, part, items, kind):
    if kind == 'gpu':                                 # dST in stats_gpu_*, i3PCF in stats_gpu_i3pcf_<SET>_*
        out = []
        base = mm.resolve(part['out'])
        dst = [x for x in items if not x[1].startswith('i3pcf_')]
        if dst:
            out += _check_file(mm.output_path(mock, base, 'stats_gpu'), dst)
        for st in sorted({x[0] for x in items if x[1].startswith('i3pcf_')}):     # one i3PCF file per sample
            out += _check_file(mg.i3pcf_path(mock, base, st), [x for x in items if x[0] == st and x[1].startswith('i3pcf_')])
        return out
    return _check_file(mm.output_path(mock, mm.resolve(part['out']), 'stats'), items)


def _check_file(path, items):
    if not path.exists():
        return [f'{path.name}: missing']
    problems = []
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        for st, x, h in items:
            k = f'{st}/{x}'
            if f'{k}/config_hash' not in keys:
                problems.append(f'{path.name}: {k} missing')
            elif str(z[f'{k}/config_hash']) != h:
                problems.append(f'{path.name}: {k} other configuration')
            elif f'{k}/values' in keys and not np.all(np.isfinite(z[f'{k}/values'])):
                problems.append(f'{path.name}: {k} non-finite values')
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('plan')
    ap.add_argument('sims', nargs='+')
    ap.add_argument('--list')
    ap.add_argument('--no-write', action='store_true')
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text())
    cfg = json.loads(mm.resolve(plan.get('config', 'config/measure.json')).read_text())
    parts = {k: plan[k] for k in ('cpu', 'gpu') if plan.get(k)}
    items = {k: expected(cfg, p, k) for k, p in parts.items()}
    released, incomplete = [], {}
    for sim in a.sims:
        problems = []
        for m in plan.get('models', ['halo', 'nla']):
            for b in plan.get('baryons', [0, 1]):
                for r in plan.get('rots', [0, 1, 2, 3]):
                    mock = mm.Mock(sim, m, b, r, cfg)
                    for k, p in parts.items():
                        problems += [f'{m} b{b} r{r} {x}' for x in check_task(mock, p, items[k], k)]
        if problems:
            incomplete[sim] = problems
            continue
        released.append(sim)
        if not a.no_write:
            for k, p in parts.items():
                d = Path(mm.resolve(p['out'])) / mm.Mock(sim, 'halo', 0, 0, cfg).sim_id
                (d / f'release_{k}.json').write_text(json.dumps(dict(
                    sim=str(sim), plan=plan, items=[list(x) for x in items[k]], code=mm.code_version(),
                    time=time.strftime('%Y-%m-%dT%H:%M:%S')), indent=1, default=str))
    for sim in released:
        print('RELEASED', sim)
    for sim, pr in incomplete.items():
        print('KEEP', sim, f'({len(pr)} missing; first: {pr[0]})')
    if a.list:
        Path(a.list).write_text(''.join(f'{s}\n' for s in released))
    print(f'{len(released)} released, {len(incomplete)} kept')


if __name__ == '__main__':
    main()
