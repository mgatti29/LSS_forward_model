#!/usr/bin/env python3
"""Compare two measure_mocks.py output trees entry by entry (values and labels of every <set>/<stat>).

usage: compare_outputs.py NEW_ROOT REF_ROOT [--rtol 0]   exit 1 if anything differs beyond rtol or is missing.
Used to check that a code change leaves the measured data vectors bit-identical (rtol 0).
"""
import sys
from pathlib import Path

import numpy as np


def main():
    new, ref = Path(sys.argv[1]), Path(sys.argv[2])
    rtol = float(sys.argv[sys.argv.index('--rtol') + 1]) if '--rtol' in sys.argv else 0.0
    files = sorted(ref.rglob('stats_*.npz'))
    if not files:
        sys.exit(f'no stats files in {ref}')
    bad = 0
    for fr in files:
        fn = new/fr.relative_to(ref)
        if not fn.exists():
            print(f'MISSING {fn}')
            bad += 1
            continue
        with np.load(fr) as a, np.load(fn) as b:
            for k in sorted(x for x in a.files if x.endswith('/values')):
                lab = k.replace('/values', '/labels')
                if k not in b.files:
                    print(f'MISSING {fn}:{k}')
                    bad += 1
                    continue
                same_lab = np.array_equal(a[lab], b[lab])
                x, y = a[k], b[k]
                ok = x.shape == y.shape and (np.array_equal(x, y) if rtol == 0 else np.allclose(y, x, rtol=rtol, atol=0))
                d = float(np.max(np.abs(y - x)/np.maximum(np.abs(x), 1e-300), initial=0)) if x.shape == y.shape else np.inf
                print(f'{"PASS" if ok and same_lab else "FAIL"} {fr.relative_to(ref)} {k} n={x.size} max rel {d:.2e}')
                bad += not (ok and same_lab)
    print(f'{bad} differences')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
