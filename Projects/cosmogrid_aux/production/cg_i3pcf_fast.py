#!/usr/bin/env python3
"""CosmoGrid-side wrapper of the FROZEN production measure_gpu.py for the i3PCF phase (proposal under test; the
frozen pipeline is imported, never modified).

Only the execution layout changes, nothing that enters the measurement or its config_hash:
  CG_I3PCF_GROUPS=all   all aperture scales of a sample in ONE geometry group (measure_gpu.i3pcf_groups, documented as
                        'execution layout only, not hashed'; the production layout [[50,110],[70,30]] / NGC
                        [[50],[70,110],[30]] was sized for A100-40GB, the campaign uses hbm80g nodes).  Effect: one
                        geometry load and ONE input preparation (band limit, ~20 s CPU) per (task, sample) instead of
                        2-3 of each.
  CG_I3PCF_GROUPS=prod  production layout (control).
Prefetch parallelism is an existing CLI option of measure_gpu.py (--prefetch N --prep-threads T).
usage: same arguments as measure_gpu.py (run from the frozen measure directory, GPU env sourced).
"""
import os
import sys

MEASURE = os.environ.get('MEASURE', '/pscratch/sd/m/mgatti/lfm_sc_lpor_batched/Projects/des_decade_run/measure')
sys.path.insert(0, MEASURE)
import measure_gpu as mg                       # noqa: E402  (frozen)

_orig_groups = mg.i3pcf_groups


def _groups(cfg, obs, scales=None):
    if os.environ.get('CG_I3PCF_GROUPS', 'all') == 'prod':
        return _orig_groups(cfg, obs, scales)
    flat = [t for g in _orig_groups(cfg, obs, scales) for t in g]
    return [flat] if flat else []


mg.i3pcf_groups = _groups

if __name__ == '__main__':
    if '--stats' in sys.argv and 'dst' in sys.argv[sys.argv.index('--stats') + 1:]:
        raise SystemExit('cg_i3pcf_fast.py: i3PCF phase only (--stats i3pcf)')
    sys.argv[0] = os.path.join(MEASURE, 'measure_gpu.py')
    mg.main()
